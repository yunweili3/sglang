"""Responses output_text logprobs report a token's raw bytes.

The engine's token text is a display string: a fragment of a multi-byte
character reads as U+FFFD. ``bytes`` must be the token's own bytes (recovered
from the token id on a byte-level tokenizer, as chat does), and two fragment
candidates that display alike are two top-logprob entries, not one.
"""

import unittest

from sglang.srt.entrypoints.openai.serving_responses import _build_output_text_logprobs
from sglang.srt.entrypoints.openai.utils import _build_byte_decoder
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_BYTE_ENCODER = {b: ch for ch, b in _build_byte_decoder().items()}
# id -> raw bytes: 1 and 2 are the first two bytes of one emoji (fragments that
# both display as U+FFFD), 3 is " a".
_PIECES = {1: bytes([0xF0, 0x9F]), 2: bytes([0xF0, 0x9E]), 3: b" a"}


class _ByteLevelTokenizer:
    is_byte_level = True

    def convert_ids_to_tokens(self, token_id):
        return "".join(_BYTE_ENCODER[b] for b in _PIECES[token_id])


class TestResponsesLogprobBytes(CustomTestCase):
    def test_fragment_tokens_keep_their_bytes_and_candidates(self):
        meta_info = {
            "output_token_logprobs": [(-0.1, 1, "�"), (-0.2, 3, " a")],
            "output_top_logprobs": [
                [(-0.1, 1, "�"), (-2.0, 2, "�")],
                [(-0.2, 3, " a")],
            ],
        }
        first, second = _build_output_text_logprobs(meta_info, _ByteLevelTokenizer())
        self.assertEqual(first.token, "�")
        self.assertEqual(first.bytes, [0xF0, 0x9F])
        self.assertEqual(
            [(t.bytes, t.logprob) for t in first.top_logprobs],
            [([0xF0, 0x9F], -0.1), ([0xF0, 0x9E], -2.0)],
        )
        self.assertEqual(second.bytes, list(b" a"))
        self.assertEqual([t.token for t in second.top_logprobs], [" a"])

    def test_non_byte_level_tokenizer_uses_the_text(self):
        class SentencePiece:
            is_byte_level = False

        (entry,) = _build_output_text_logprobs(
            {"output_token_logprobs": [(-0.1, 7, "é")]}, SentencePiece()
        )
        self.assertEqual(entry.bytes, list("é".encode("utf-8")))
        self.assertEqual(entry.top_logprobs, [])


if __name__ == "__main__":
    unittest.main()
