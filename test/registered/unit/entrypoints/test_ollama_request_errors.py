"""Ollama endpoints answer a rejected request with a 400, not a 500.

An invalid option (wrong type, or a value the sampling params refuse) used to
surface as an Internal Server Error, or as an empty 200 stream. An empty
``messages`` list is Ollama's model-load request, answered done like an empty
/api/generate prompt.
"""

import asyncio
import json
import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.ollama.protocol import (
    OllamaChatRequest,
    OllamaGenerateRequest,
)
from sglang.srt.entrypoints.ollama.serving import OllamaServing
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Manager:
    """Answers "ok" in two chunks, or raises the engine's ValueError for top_p 0."""

    served_model_name = "m"

    def __init__(self):
        self.tokenizer = SimpleNamespace(
            apply_chat_template=lambda messages, **kwargs: [1, 2, 3]
        )

    def generate_request(self, obj, raw_request):
        async def gen():
            if obj.sampling_params.get("top_p") == 0:
                raise ValueError("top_p must be in (0, 1], got 0.")
            meta = {"prompt_tokens": 3, "completion_tokens": 1, "finish_reason": None}
            if obj.stream:
                yield {"text": "o", "meta_info": dict(meta)}
            meta["finish_reason"] = {"type": "stop"}
            yield {"text": "ok", "meta_info": dict(meta)}

        return gen()


def _run(coro):
    return asyncio.run(coro)


async def _body(response):
    if hasattr(response, "body_iterator"):
        parts = [part async for part in response.body_iterator]
        return [json.loads(line) for part in parts for line in part.splitlines()]
    return response


class OllamaRequestErrorTestCase(CustomTestCase):
    def setUp(self):
        self.serving = OllamaServing(_Manager())

    def _chat(self, **kwargs):
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        payload.update(kwargs)
        return self._call(self.serving.handle_chat(OllamaChatRequest(**payload), None))

    def _generate(self, **kwargs):
        payload = {"model": "m", "prompt": "hi"}
        payload.update(kwargs)
        return self._call(
            self.serving.handle_generate(OllamaGenerateRequest(**payload), None)
        )

    @staticmethod
    def _call(handler):
        """Await the handler and read a stream on one loop, as the server does."""

        async def run():
            response = await handler
            if response.__class__.__name__ == "StreamingResponse":
                return await _body(response)
            return response

        return _run(run())

    def assert_rejected(self, response, fragment):
        self.assertEqual(response.status_code, 400)
        self.assertIn(fragment, json.loads(response.body)["error"])

    def test_invalid_options_are_a_400(self):
        for call in (self._chat, self._generate):
            for stream in (False, True):
                with self.subTest(call=call.__name__, stream=stream):
                    self.assert_rejected(
                        call(stream=stream, options={"temperature": "hot"}),
                        "options.temperature must be a number",
                    )
                    self.assert_rejected(
                        call(stream=stream, options={"stop": [1]}),
                        "options.stop must be a string",
                    )
                    # The engine's own refusal, raised on the first chunk.
                    self.assert_rejected(
                        call(stream=stream, options={"top_p": 0}),
                        "top_p must be in (0, 1]",
                    )

    def test_empty_messages_load_the_model(self):
        response = self._chat(messages=[], stream=False)
        self.assertTrue(response.done)
        self.assertEqual(response.message.content, "")
        (line,) = self._chat(messages=[], stream=True)
        self.assertTrue(line["done"])

    def test_valid_requests_still_answer(self):
        response = self._chat(stream=False, options={"temperature": 0, "stop": "x"})
        self.assertEqual(response.message.content, "ok")
        lines = self._generate(stream=True, options={"top_p": 0.5})
        self.assertEqual(lines[0]["response"], "o")
        self.assertTrue(lines[-1]["done"])


if __name__ == "__main__":
    unittest.main()
