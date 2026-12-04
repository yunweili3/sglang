"""User-supplied embedding input_ids are bounded by the vocabulary.

An id at or past the vocabulary indexes the embedding table out of bounds: on
CUDA a device-side assert that kills the server. A negative id wraps to the end
of the table. Both are a 400 at request entry; a multimodal prompt's placeholder
ids are not checked here.
"""

import unittest
from types import SimpleNamespace

from sglang.srt.managers.io_struct import EmbeddingReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEmbeddingInputIdsValidation(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.manager = TokenizerManager.__new__(TokenizerManager)
        self.manager.max_req_len = 128
        self.manager.max_req_input_len = 122
        self.manager.num_reserved_tokens = 0
        self.manager.allow_auto_truncate = False
        self.manager.validate_total_tokens = False
        self.manager.is_generation = False
        self.manager.model_config = SimpleNamespace(
            joint_head_config=None,
            pointer_head=None,
            vocab_size=32,
            token_id_vocab_size=32,
        )

    def _validate(self, input_ids, *, is_multimodal=False, text=None):
        req = EmbeddingReqInput(input_ids=input_ids, text=text, sampling_params={})
        self.manager._validate_one_request(
            req,
            input_ids if input_ids is not None else [1, 2],
            is_multimodal=is_multimodal,
        )

    def test_out_of_vocabulary_ids_are_rejected(self):
        for bad in (32, 999999, -1):
            with self.subTest(token_id=bad):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"out-of-vocabulary token id {bad}; valid range is \[0, 32\)",
                ):
                    self._validate([1, bad])

    def test_in_vocabulary_and_tokenized_inputs_pass(self):
        self._validate([0, 31])
        # Text is tokenized by the server, so its ids are not re-checked here.
        self._validate(None, text="hi")
        # A multimodal prompt carries placeholder ids the processor expands.
        self._validate([1, 999999], is_multimodal=True)


if __name__ == "__main__":
    unittest.main()
