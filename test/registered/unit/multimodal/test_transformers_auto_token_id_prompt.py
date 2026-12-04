"""Token-id prompts with media on the Transformers-backend processor."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.multimodal.processors.transformers_auto import (
    TransformersAutoMultimodalProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StopAfterProcessor(Exception):
    pass


class TestTransformersAutoTokenIdPrompt(CustomTestCase):
    def _run(self, prompt):
        processor = object.__new__(TransformersAutoMultimodalProcessor)
        processor._load_images = MagicMock(return_value=[object()])
        processor.mm_tokens = SimpleNamespace(image_token=None)
        processor._processor = SimpleNamespace(
            tokenizer=SimpleNamespace(decode=lambda ids: f"decoded:{ids}")
        )
        processor._apply_hf_processor = MagicMock(side_effect=_StopAfterProcessor)
        request = SimpleNamespace(video_data=None)
        with self.assertRaises(_StopAfterProcessor):
            asyncio.run(
                processor.process_mm_data_async(["image"], None, prompt, request)
            )
        return processor._apply_hf_processor.call_args.kwargs["text"]

    def test_token_ids_are_decoded_for_the_hf_processor(self):
        """The HF processor fails with a TypeError (HTTP 500) on a list of ids."""
        self.assertEqual(self._run([1, 2, 3]), "decoded:[1, 2, 3]")

    def test_text_prompt_is_passed_unchanged(self):
        self.assertEqual(self._run("<image> hi"), "<image> hi")


if __name__ == "__main__":
    unittest.main()
