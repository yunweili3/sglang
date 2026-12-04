"""Media sent to the Transformers-backend processor without a placeholder."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.transformers_auto import (
    TransformersAutoMultimodalProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

IMAGE_TOKEN_ID = 9


class TestTransformersAutoMissingPlaceholder(CustomTestCase):
    def _make_processor(self, image_token_id=IMAGE_TOKEN_ID):
        processor = object.__new__(TransformersAutoMultimodalProcessor)
        processor.ATTR_NAME_TO_MODALITY = {"pixel_values": Modality.IMAGE}
        processor.FEATURE_NAMES = ["pixel_values"]
        processor.mm_tokens = SimpleNamespace(
            image_token_id=image_token_id, video_token_id=None, audio_token_id=None
        )
        return processor

    def _output(self, input_ids):
        return {
            "input_ids": input_ids.unsqueeze(0),
            "pixel_values": torch.zeros(1, 3, 4, 4),
        }

    def test_image_without_placeholder_is_a_client_error(self):
        """Used to reach the model forward and take the scheduler down."""
        processor = self._make_processor()
        input_ids = torch.tensor([1, 2, 3])

        with self.assertRaisesRegex(ValueError, "no image placeholder"):
            processor._build_mm_items(self._output(input_ids), input_ids)

    def test_image_with_placeholder_gets_its_offsets(self):
        processor = self._make_processor()
        input_ids = torch.tensor([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2])

        items = processor._build_mm_items(self._output(input_ids), input_ids)

        self.assertEqual(items[0].offsets, [(1, 2)])

    def test_placeholder_count_must_match_the_images(self):
        """Fewer placeholders than images also failed in the model forward."""
        processor = self._make_processor()
        processor.mm_tokens.image_token = "<image>"
        images = [object(), object()]

        with self.assertRaisesRegex(ValueError, "1 image placeholders for 2 images"):
            processor._check_image_placeholder_count("<image>\nhi", images)
        with self.assertRaisesRegex(ValueError, "3 image placeholders for 2 images"):
            processor._check_image_placeholder_count("<image><image><image>", images)

        processor._check_image_placeholder_count("<image> and <image>", images)
        # Another placeholder string, token ids, or no images: not checked here.
        processor._check_image_placeholder_count("<start_of_image> hi", images)
        processor._check_image_placeholder_count([1, 2, 3], images)
        processor._check_image_placeholder_count("<image>", [])

    def test_unknown_placeholder_id_is_left_alone(self):
        processor = self._make_processor(image_token_id=None)
        input_ids = torch.tensor([1, 2, 3])

        items = processor._build_mm_items(self._output(input_ids), input_ids)

        self.assertEqual(len(items), 1)


if __name__ == "__main__":
    unittest.main()
