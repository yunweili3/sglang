"""Item status when a Responses generation stops at the token limit.

OpenAI reports the item being written when ``max_output_tokens`` cut the
generation off as ``incomplete``; earlier items stay ``completed`` (the harmony
stream already does this). These cover the non-harmony path, unary and streamed.
"""

import unittest

from utils import StreamFixture, event_payloads, make_serving

from sglang.srt.entrypoints.openai.protocol import ResponsesRequest
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _request(**kwargs) -> ResponsesRequest:
    payload = {"model": "x", "input": "count", "store": False}
    payload.update(kwargs)
    return ResponsesRequest(**payload)


def _chunk(text, completion_tokens, finish_type=None):
    return {
        "text": text,
        "meta_info": {
            "id": "rid",
            "prompt_tokens": 5,
            "completion_tokens": completion_tokens,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "finish_reason": {"type": finish_type} if finish_type else None,
        },
    }


class TruncatedItemStatusTestCase(CustomTestCase):
    def _serving(self):
        serving = make_serving()
        serving.reasoning_parser = None
        serving.tool_call_parser = None
        return serving

    def test_unary_message_cut_at_the_limit_is_incomplete(self):
        serving = self._serving()
        for finish, expected in (
            ({"type": "length", "length": 4}, "incomplete"),
            ({"type": "stop", "matched": None}, "completed"),
            (None, "completed"),
        ):
            with self.subTest(finish=finish):
                (message,) = serving._make_response_output_items(
                    _request(),
                    "1, 2, 3,",
                    None,
                    require_reasoning=False,
                    finish_reason=finish,
                )
                self.assertEqual(message.type, "message")
                self.assertEqual(message.status, expected)

    def test_streamed_message_cut_at_the_limit_is_incomplete(self):
        for finish_type, expected in (("length", "incomplete"), ("stop", "completed")):
            with self.subTest(finish=finish_type):
                serving = self._serving()
                request = _request(stream=True)
                events = StreamFixture(serving, request).run(
                    [_chunk("1, 2,", 2), _chunk("1, 2, 3,", 3, finish_type)]
                )
                payloads = event_payloads(events)
                done = [
                    p["item"]
                    for p in payloads
                    if p.get("type") == "response.output_item.done"
                    and p["item"]["type"] == "message"
                ]
                self.assertEqual([item["status"] for item in done], [expected])
                final = [
                    p["response"]
                    for p in payloads
                    if p.get("type") in ("response.completed", "response.incomplete")
                ]
                self.assertEqual(final[-1]["output"][-1]["status"], expected)


if __name__ == "__main__":
    unittest.main()
