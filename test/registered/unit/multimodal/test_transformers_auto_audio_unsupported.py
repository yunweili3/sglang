"""Audio sent to a Transformers-backend model that has no audio token."""

import asyncio
import unittest
from types import SimpleNamespace

from sglang.srt.multimodal.processors.transformers_auto import (
    TransformersAutoMultimodalProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTransformersAutoAudioUnsupported(CustomTestCase):
    def test_audio_without_audio_token_is_a_client_error(self):
        """Used to fail with a TypeError (HTTP 500) while building the prompt."""
        processor = object.__new__(TransformersAutoMultimodalProcessor)
        processor.mm_tokens = SimpleNamespace(audio_token=None, audio_token_id=None)
        request = SimpleNamespace(video_data=None)

        with self.assertRaisesRegex(ValueError, "does not support audio"):
            asyncio.run(
                processor.process_mm_data_async(
                    None, ["data:audio/wav;base64,AAAA"], "Describe.", request
                )
            )


if __name__ == "__main__":
    unittest.main()
