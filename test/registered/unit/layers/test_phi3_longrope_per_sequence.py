"""LongRoPE (Phi-3.5, Phi-4-mini) must pick short or long factors per sequence,
not once for the whole forward batch."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.srt.layers.rotary_embedding.rope_variant import (
    Phi3LongRoPEScaledRotaryEmbedding,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.llama import LlamaAttention
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

HEAD_SIZE = 8
ORIGINAL_MAX = 16
SHORT_LEN = 5
LONG_LEN = ORIGINAL_MAX + 4


class _Identity(nn.Module):
    def forward(self, x):
        return x, None


class _RecordingAttention(nn.Module):
    layer_id = 0

    def forward(self, q, k, v, forward_batch):
        self.q, self.k = q, k
        return q


def _attention():
    attn = LlamaAttention.__new__(LlamaAttention)
    nn.Module.__init__(attn)
    attn.q_size = attn.kv_size = HEAD_SIZE
    attn.qkv_proj = _Identity()
    attn.o_proj = _Identity()
    attn.attn = _RecordingAttention()
    attn.rotary_emb = Phi3LongRoPEScaledRotaryEmbedding(
        head_size=HEAD_SIZE,
        rotary_dim=HEAD_SIZE,
        max_position_embeddings=64,
        original_max_position_embeddings=ORIGINAL_MAX,
        base=10000,
        is_neox_style=True,
        dtype=torch.float32,
        short_factor=[1.0, 1.1, 1.2, 1.3],
        long_factor=[1.0, 2.0, 4.0, 8.0],
    )
    return attn


def _extend_batch(seq_lens):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        seq_lens=torch.tensor(seq_lens),
        extend_seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
    )


def _decode_batch(seq_lens):
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        seq_lens=torch.tensor(seq_lens),
        extend_seq_lens=None,
    )


def _rotated_q(attn, positions, qkv, forward_batch):
    attn(torch.tensor(positions), qkv, forward_batch)
    return attn.attn.q


class TestPhi3LongRoPEPerSequence(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.attn = _attention()
        self.qkv_short = torch.randn(SHORT_LEN, 3 * HEAD_SIZE)
        self.qkv_long = torch.randn(LONG_LEN, 3 * HEAD_SIZE)

    def test_prefill_short_request_ignores_long_request_in_batch(self):
        short_pos, long_pos = list(range(SHORT_LEN)), list(range(LONG_LEN))
        alone_short = _rotated_q(
            self.attn, short_pos, self.qkv_short, _extend_batch([SHORT_LEN])
        )
        alone_long = _rotated_q(
            self.attn, long_pos, self.qkv_long, _extend_batch([LONG_LEN])
        )
        batched = _rotated_q(
            self.attn,
            short_pos + long_pos,
            torch.cat([self.qkv_short, self.qkv_long]),
            _extend_batch([SHORT_LEN, LONG_LEN]),
        )
        torch.testing.assert_close(batched[:SHORT_LEN], alone_short)
        torch.testing.assert_close(batched[SHORT_LEN:], alone_long)
        # The two factor sets really differ at these positions.
        self.assertFalse(
            torch.allclose(alone_long[1:SHORT_LEN], alone_short[1:], atol=1e-3)
        )

    def test_decode_short_request_ignores_long_request_in_batch(self):
        qkv = torch.randn(2, 3 * HEAD_SIZE)
        short_pos, long_pos = SHORT_LEN - 1, LONG_LEN - 1
        alone_short = _rotated_q(
            self.attn, [short_pos], qkv[:1], _decode_batch([SHORT_LEN])
        )
        alone_long = _rotated_q(
            self.attn, [long_pos], qkv[1:], _decode_batch([LONG_LEN])
        )
        batched = _rotated_q(
            self.attn, [short_pos, long_pos], qkv, _decode_batch([SHORT_LEN, LONG_LEN])
        )
        torch.testing.assert_close(batched[:1], alone_short)
        torch.testing.assert_close(batched[1:], alone_long)

    def test_prefill_with_cached_prefix_uses_the_full_sequence_length(self):
        # Only the last 3 tokens of a long sequence are computed; they must
        # still use the long factors, also when their positions are small.
        rope = self.attn.rotary_emb
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor([SHORT_LEN, LONG_LEN]),
            extend_seq_lens=torch.tensor([2, 3], dtype=torch.int32),
        )
        positions = torch.tensor([3, 4, LONG_LEN - 3, LONG_LEN - 2, LONG_LEN - 1])
        self.assertEqual(
            rope.per_token_seq_lens(batch, positions).tolist(),
            [SHORT_LEN, SHORT_LEN, LONG_LEN, LONG_LEN, LONG_LEN],
        )

    def test_padded_graph_batch(self):
        # A prefill CUDA graph pads request slots (zero-length) and tokens.
        rope = self.attn.rotary_emb
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor([SHORT_LEN, LONG_LEN, 0, 0]),
            extend_seq_lens=torch.tensor([SHORT_LEN, 2, 0, 0], dtype=torch.int32),
        )
        seq_lens = rope.per_token_seq_lens(batch, torch.zeros(SHORT_LEN + 4).long())
        self.assertEqual(
            seq_lens.tolist(), [SHORT_LEN] * SHORT_LEN + [LONG_LEN] * 2 + [0, 0]
        )

    def test_unknown_layout_keeps_batch_wide_selection(self):
        rope = self.attn.rotary_emb
        positions = torch.arange(4)
        self.assertIsNone(rope.per_token_seq_lens(None, positions))
        batch = _extend_batch([SHORT_LEN])
        batch.extend_seq_lens = None
        self.assertIsNone(rope.per_token_seq_lens(batch, positions))


if __name__ == "__main__":
    unittest.main()
