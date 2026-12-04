"""Video inputs of the Transformers-backend processor go through the media loader."""

import asyncio
import base64
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from sglang.srt.multimodal.processors.transformers_auto import (
    TransformersAutoMultimodalProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42"
VIDEO_DATA_URL = "data:video/mp4;base64," + base64.b64encode(VIDEO_BYTES).decode()


class _StopAfterProcessor(Exception):
    pass


class TestTransformersAutoVideoLoading(CustomTestCase):
    def _make_processor(self):
        processor = object.__new__(TransformersAutoMultimodalProcessor)
        processor._load_images = MagicMock(return_value=[])
        processor.mm_tokens = SimpleNamespace(image_token=None)
        processor._is_undecodable_video = MagicMock(return_value=False)
        return processor

    def test_hf_processor_gets_a_local_copy_not_the_client_string(self):
        """HF would fetch a URL itself and cannot read a data: URL at all."""
        processor = self._make_processor()
        seen = {}

        def apply_hf_processor(text, images=None, videos=None):
            seen["videos"] = videos
            with open(videos[0], "rb") as f:
                seen["content"] = f.read()
            raise _StopAfterProcessor

        processor._apply_hf_processor = apply_hf_processor
        request = SimpleNamespace(video_data=[VIDEO_DATA_URL])

        with self.assertRaises(_StopAfterProcessor):
            asyncio.run(processor.process_mm_data_async(None, None, "text", request))

        self.assertNotEqual(seen["videos"][0], VIDEO_DATA_URL)
        self.assertEqual(seen["content"], VIDEO_BYTES)
        self.assertFalse(os.path.exists(seen["videos"][0]))

    def test_private_host_url_is_rejected_before_the_hf_processor(self):
        processor = self._make_processor()
        processor._apply_hf_processor = MagicMock()
        request = SimpleNamespace(video_data=["http://127.0.0.1:9/video.mp4"])

        with self.assertRaises(ValueError):
            asyncio.run(processor.process_mm_data_async(None, None, "text", request))

        processor._apply_hf_processor.assert_not_called()

    def test_payload_that_is_not_a_video_is_a_client_error(self):
        """The HF decoder error used to surface as a 500."""
        processor = self._make_processor()
        processor._apply_hf_processor = MagicMock(side_effect=RuntimeError("decode"))
        processor._is_undecodable_video = MagicMock(return_value=True)
        request = SimpleNamespace(video_data=[VIDEO_DATA_URL])

        with self.assertRaisesRegex(ValueError, "Could not decode video"):
            asyncio.run(processor.process_mm_data_async(None, None, "text", request))

    def test_other_processor_errors_are_not_blamed_on_the_video(self):
        processor = self._make_processor()
        processor._apply_hf_processor = MagicMock(side_effect=RuntimeError("other"))
        processor._is_undecodable_video = MagicMock(return_value=False)
        request = SimpleNamespace(video_data=[VIDEO_DATA_URL])

        with self.assertRaisesRegex(RuntimeError, "other"):
            asyncio.run(processor.process_mm_data_async(None, None, "text", request))

    def test_decoded_frames_pass_through(self):
        processor = self._make_processor()
        processor._apply_hf_processor = MagicMock(side_effect=_StopAfterProcessor)
        frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
        request = SimpleNamespace(video_data=[frames])

        with self.assertRaises(_StopAfterProcessor):
            asyncio.run(processor.process_mm_data_async(None, None, "text", request))

        videos = processor._apply_hf_processor.call_args.kwargs["videos"]
        self.assertIs(videos[0], frames)


if __name__ == "__main__":
    unittest.main()
