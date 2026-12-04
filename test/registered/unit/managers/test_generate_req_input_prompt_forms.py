"""A generate request names exactly one prompt form.

Two of text / input_ids / input_embeds used to pass validation unless all three
were set, and input_ids then won silently over the text.
"""

import unittest

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGenerateReqInputPromptForms(CustomTestCase):
    def _normalize(self, **kwargs):
        GenerateReqInput(sampling_params={}, **kwargs).normalize_batch_and_arguments()

    def test_two_prompt_forms_are_rejected(self):
        for kwargs, names in (
            ({"text": "Hi", "input_ids": [1]}, "text and input_ids"),
            ({"text": "Hi", "input_embeds": [[0.0]]}, "text and input_embeds"),
            ({"input_ids": [1], "input_embeds": [[0.0]]}, "input_ids and input_embeds"),
            (
                {"text": "Hi", "input_ids": [1], "input_embeds": [[0.0]]},
                "text and input_ids and input_embeds",
            ),
        ):
            with self.subTest(names=names):
                with self.assertRaisesRegex(
                    ValueError, f"{names} cannot be provided at the same time"
                ):
                    self._normalize(**kwargs)

    def test_one_prompt_form_is_accepted(self):
        self._normalize(text="Hi")
        self._normalize(input_ids=[1, 2])
        self._normalize(text=["a", "b"])
        with self.assertRaisesRegex(
            ValueError, "Either text, input_ids or input_embeds"
        ):
            self._normalize()


if __name__ == "__main__":
    unittest.main()
