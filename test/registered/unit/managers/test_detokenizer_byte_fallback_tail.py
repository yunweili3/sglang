"""A finished output cut inside a byte-fallback character keeps the complete
characters before the cut."""

import unittest
from array import array
from types import SimpleNamespace

from sglang.srt.managers import incremental_detokenize
from sglang.srt.managers.detokenizer_manager import DetokenizerManager
from sglang.srt.managers.incremental_detokenize import (
    DetokenizeHeader,
    DetokenizeStateTable,
)
from sglang.srt.managers.io_struct import flatten_output_ids
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _byte_pieces(text: str):
    return [f"<0x{b:02X}>" for b in text.encode("utf-8")]


class _ByteFallbackTokenizer:
    """HF's ByteFallback: a run of byte pieces decodes as a whole, and one
    invalid byte turns every byte of the run into U+FFFD."""

    def __init__(self, pieces):
        self.pieces = pieces

    def convert_ids_to_tokens(self, ids):
        return [self.pieces[i] for i in ids]

    def decode(self, ids, **kwargs):
        out, run = [], bytearray()

        def flush():
            try:
                out.append(run.decode("utf-8"))
            except UnicodeDecodeError:
                out.append("�" * len(run))
            run.clear()

        for piece in self.convert_ids_to_tokens(ids):
            if piece.startswith("<0x"):
                run.append(int(piece[3:5], 16))
            else:
                flush()
                out.append(piece)
        flush()
        return "".join(out)

    def batch_decode(self, ids_list, **kwargs):
        return [self.decode(ids, **kwargs) for ids in ids_list]


def _detokenizer(tokenizer):
    detok = DetokenizerManager.__new__(DetokenizerManager)
    detok.tokenizer = tokenizer
    detok.vocab_size = None
    detok.detokenize_state_table = DetokenizeStateTable(capacity=4)
    detok.disable_tokenizer_batch_decode = False
    return detok


def _run(detok, prompt_ids, chunks):
    """Feed one request's output ids in chunks (the last one finishes it) and
    return the text of each step."""
    header = DetokenizeHeader(
        prompt_tail_ids=array("q", prompt_ids),
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
        no_stop_trim=False,
        http_worker_ipc="worker",
    )
    texts, sent = [], 0
    for step, ids in enumerate(chunks):
        sent += len(ids)
        flat, offsets = flatten_output_ids([ids])
        recv = SimpleNamespace(
            rids=["r"],
            detokenize_headers=[header] if step == 0 else None,
            beam_search_output=None,
            completion_tokens=[sent],
            finished_reasons=[{"type": "length"} if step == len(chunks) - 1 else None],
            output_ids_flat=flat,
            output_ids_offsets=offsets,
        )
        states = detok._update_detokenize_states(recv)
        texts += detok._decode_batch_token_id_output(recv, states)
    return texts


class TestByteFallbackTail(CustomTestCase):
    def test_incomplete_tail_length(self):
        self.assertEqual(
            incremental_detokenize.incomplete_byte_fallback_tail(_byte_pieces("😀")), 0
        )
        self.assertEqual(
            incremental_detokenize.incomplete_byte_fallback_tail(
                _byte_pieces("😀")[:2]
            ),
            2,
        )
        self.assertEqual(
            incremental_detokenize.incomplete_byte_fallback_tail(
                _byte_pieces("é😀") + _byte_pieces("🦀")[:3]
            ),
            3,
        )
        self.assertEqual(
            incremental_detokenize.incomplete_byte_fallback_tail(
                ["ok"] + _byte_pieces("中")[:1]
            ),
            1,
        )
        self.assertEqual(
            incremental_detokenize.incomplete_byte_fallback_tail(["ok", "x"]), 0
        )
        # Only continuation bytes in view: nothing to repair.
        self.assertEqual(
            incremental_detokenize.incomplete_byte_fallback_tail(["<0x9F>", "<0x98>"]),
            0,
        )

    def test_finished_text_keeps_complete_characters(self):
        pieces = ["▁hi"] + _byte_pieces("😀🎉") + _byte_pieces("🦀")[:2]
        tokenizer = _ByteFallbackTokenizer(pieces)
        manager = DetokenizerManager.__new__(DetokenizerManager)
        manager.tokenizer = tokenizer
        ids = list(range(len(pieces)))
        garbled = tokenizer.decode(ids)
        self.assertEqual(garbled, "▁hi" + "�" * 10)
        repaired = manager._repair_cut_byte_fallback_tail(
            ids,
            garbled,
            min_len=1,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
        )
        self.assertEqual(repaired, "▁hi😀🎉��")
        # A complete ending, or a cut that reaches into the committed context,
        # is left as decoded.
        complete = tokenizer.decode(ids[:-2])
        self.assertEqual(
            manager._repair_cut_byte_fallback_tail(
                ids[:-2],
                complete,
                min_len=1,
                skip_special_tokens=True,
                spaces_between_special_tokens=True,
            ),
            complete,
        )
        self.assertEqual(
            manager._repair_cut_byte_fallback_tail(
                ids,
                garbled,
                min_len=len(ids) - 1,
                skip_special_tokens=True,
                spaces_between_special_tokens=True,
            ),
            garbled,
        )

    def test_unary_and_stream_keep_the_characters_before_a_cut(self):
        # An output stopped by max_new_tokens two bytes into an emoji.
        pieces = ["Q", "A"] + _byte_pieces("😀🎉") + _byte_pieces("🦀")[:2]
        tokenizer = _ByteFallbackTokenizer(pieces)
        out_ids = list(range(1, len(pieces)))
        unary = _run(_detokenizer(tokenizer), [0], [out_ids])
        self.assertEqual("".join(unary), "A😀🎉��")
        stream = _run(_detokenizer(tokenizer), [0], [[i] for i in out_ids])
        self.assertEqual("".join(stream), "A😀🎉��")

    def test_unary_complete_output_is_unchanged(self):
        pieces = ["Q", "A"] + _byte_pieces("😀🎉")
        tokenizer = _ByteFallbackTokenizer(pieces)
        out_ids = list(range(1, len(pieces)))
        self.assertEqual(
            "".join(_run(_detokenizer(tokenizer), [0], [out_ids])), "A😀🎉"
        )


if __name__ == "__main__":
    unittest.main()
