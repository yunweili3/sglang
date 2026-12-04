"""Logprob token texts keep a SentencePiece piece's leading space."""

import unittest
from types import SimpleNamespace

from sglang.srt.managers import tokenizer_manager
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _StripFirstSpace:
    """A SentencePiece-style tokenizer: "▁" decodes to a space, and the
    decoder strips one leading space of the whole sequence."""

    def __init__(self, pieces):
        self.pieces = pieces

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]

    def batch_decode(self, rows):
        out = []
        for row in rows:
            text = "".join(self.pieces[i] for i in row).replace("▁", " ")
            out.append(text[1:] if text.startswith(" ") else text)
        return out


class _ByteLevel(_StripFirstSpace):
    """A byte-level BPE stand-in: spaces are part of the decoded token text."""

    def batch_decode(self, rows):
        return ["".join(self.pieces[i] for i in row).replace("Ġ", " ") for row in rows]


class TestLogprobTokenSpaces(CustomTestCase):
    def test_logprob_tokens_join_to_output_text(self):
        # "▁Paris" "." "▁is" are the output " Paris. is": decoded one by one,
        # the tokens must join back to that text.
        tok = _StripFirstSpace(["▁Paris", ".", "▁is"])
        manager = SimpleNamespace(tokenizer=tok)
        rows = TokenizerManager.detokenize_logprob_tokens(
            manager, [-0.1, -0.2, -0.3], [0, 1, 2], True
        )
        self.assertEqual([text for _, _, text in rows], [" Paris", ".", " is"])
        self.assertEqual([idx for _, idx, _ in rows], [0, 1, 2])

    def test_top_logprob_candidates_keep_their_space(self):
        tok = _StripFirstSpace(["▁Paris", "▁located", "."])
        manager = SimpleNamespace(tokenizer=tok)
        manager.detokenize_logprob_tokens = lambda *args: (
            TokenizerManager.detokenize_logprob_tokens(manager, *args)
        )
        top = TokenizerManager.detokenize_top_logprobs_tokens(
            manager, [[-0.1, -2.0], [], [-0.5]], [[0, 1], [], [2]], True
        )
        self.assertEqual([t for _, _, t in top[0]], [" Paris", " located"])
        self.assertIsNone(top[1])
        self.assertEqual([t for _, _, t in top[2]], ["."])

    def test_sentencepiece_pieces_keep_their_space(self):
        tok = _StripFirstSpace(["▁Paris", ".", "▁", "▁▁", "<0xF0>"])
        ids = [0, 1, 2, 3, 4]
        texts = tok.batch_decode([[i] for i in ids])
        self.assertEqual(texts, ["Paris", ".", "", " ", "<0xF0>"])
        self.assertEqual(
            tokenizer_manager.restore_sentencepiece_spaces(tok, ids, texts),
            [" Paris", ".", " ", "  ", "<0xF0>"],
        )

    def test_byte_level_texts_are_unchanged(self):
        tok = _ByteLevel(["ĠParis", ".", "▁odd"])
        ids = [0, 1]
        texts = tok.batch_decode([[i] for i in ids])
        self.assertEqual(
            tokenizer_manager.restore_sentencepiece_spaces(tok, ids, texts), texts
        )

    def test_tokenizer_without_pieces_is_unchanged(self):
        class NoPieces:
            def convert_ids_to_tokens(self, ids):
                raise NotImplementedError

        self.assertEqual(
            tokenizer_manager.restore_sentencepiece_spaces(NoPieces(), [1], ["x"]),
            ["x"],
        )


if __name__ == "__main__":
    unittest.main()
