"""Multi-image prompts through the Transformers-backend processor."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.transformers_auto import (
    TransformersAutoMultimodalProcessor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

IMAGE_TOKEN_ID = 9


class TestTransformersAutoMultiImage(CustomTestCase):
    def _make_processor(self):
        processor = object.__new__(TransformersAutoMultimodalProcessor)
        processor._processor = MagicMock(return_value={})
        processor.ATTR_NAME_TO_MODALITY = {
            "pixel_values": Modality.IMAGE,
            "image_sizes": Modality.IMAGE,
        }
        processor.FEATURE_NAMES = ["pixel_values"]
        processor.mm_tokens = SimpleNamespace(
            image_token_id=IMAGE_TOKEN_ID, video_token_id=None, audio_token_id=None
        )
        return processor

    def test_images_of_one_prompt_are_one_sample(self):
        """A flat list means one single-image sample per image to HF."""
        processor = self._make_processor()
        first, second = object(), object()

        processor._apply_hf_processor("prompt", images=[first, second])

        images = processor._processor.call_args.kwargs["images"]
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0], [first, second])

    def test_single_image_is_passed_unchanged(self):
        processor = self._make_processor()
        image = object()

        processor._apply_hf_processor("prompt", images=[image])

        self.assertEqual(processor._processor.call_args.kwargs["images"], [image])

    def test_batch_num_images_reaches_the_model(self):
        """The model needs the per-sample image count to pack the features."""
        processor = self._make_processor()
        input_ids = torch.tensor([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2])
        processor_output = {
            "input_ids": input_ids.unsqueeze(0),
            "pixel_values": torch.zeros(2, 1, 3, 4, 4),
            "image_sizes": torch.tensor([[4, 4], [4, 4]]),
            "batch_num_images": torch.tensor([2]),
        }

        items = processor._build_mm_items(processor_output, input_ids)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].modality, Modality.IMAGE)
        self.assertEqual(items[0].model_specific_data["batch_num_images"].tolist(), [2])

    def test_no_batch_num_images_adds_nothing(self):
        processor = self._make_processor()
        input_ids = torch.tensor([1, IMAGE_TOKEN_ID, 2])
        processor_output = {
            "input_ids": input_ids.unsqueeze(0),
            "pixel_values": torch.zeros(1, 3, 4, 4),
        }

        items = processor._build_mm_items(processor_output, input_ids)

        self.assertNotIn("batch_num_images", items[0].model_specific_data)


if __name__ == "__main__":
    unittest.main()
