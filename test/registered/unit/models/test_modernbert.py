"""How ModernBERT builds its global and local attention layers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import ModernBertConfig

from sglang.srt.configs.embedding_model_spec import (
    AttentionPattern,
    EmbeddingExecution,
    PoolingStrategy,
    resolve_embedding_model_spec,
)
from sglang.srt.configs.model_config import mixed_sliding_layer_types
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    check_layer_types_hybrid_swa_split,
)
from sglang.srt.models.modernbert import ModernBertModel
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

LOCAL_ATTENTION = 8


def _tiny_config() -> ModernBertConfig:
    return ModernBertConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        max_position_embeddings=64,
        global_attn_every_n_layers=3,
        local_attention=LOCAL_ATTENTION,
        pad_token_id=0,
    )


class TestModernBert(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )

    def test_architectures_are_registered(self):
        """The model module must import, or the registry silently skips it and
        the checkpoint falls back to the generic Transformers backend."""
        supported = ModelRegistry.get_supported_archs()
        self.assertIn("ModernBertModel", supported)
        self.assertIn("ModernBertForMaskedLM", supported)

    def test_local_layers_declare_their_window(self):
        """transformers derives `layer_types` for ModernBERT, so the runner
        splits the KV pool by it and checks every attention layer against it."""
        config = _tiny_config()
        layer_types = mixed_sliding_layer_types(config)
        self.assertEqual(
            layer_types,
            [
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
        )
        model = ModernBertModel(config)

        windows = {
            module.layer_id: module.sliding_window_size
            for module in model.modules()
            if isinstance(module, RadixAttention)
        }
        self.assertEqual(
            windows,
            {0: -1, 1: LOCAL_ATTENTION // 2, 2: LOCAL_ATTENTION // 2, 3: -1},
        )
        model_config = SimpleNamespace(
            swa_attention_layer_ids=[
                i for i, kind in enumerate(layer_types) if kind == "sliding_attention"
            ],
            hf_config=SimpleNamespace(architectures=["ModernBertModel"]),
        )
        check_layer_types_hybrid_swa_split(model=model, model_config=model_config)

    def test_embedding_spec_disables_prefix_reuse(self):
        """Every token attends to the whole input, so the server must neither
        reuse a cached prefix nor split the prefill into chunks."""
        for architecture in ("ModernBertModel", "ModernBertForMaskedLM"):
            with self.subTest(architecture=architecture):
                spec = resolve_embedding_model_spec(
                    [architecture],
                    is_embedding_requested=False,
                    is_embedding_gemma=False,
                )
                self.assertEqual(spec.family, "modernbert")
                self.assertEqual(spec.execution, EmbeddingExecution.ENCODER_ONLY)
                self.assertEqual(spec.attention, AttentionPattern.BIDIRECTIONAL)
                self.assertEqual(spec.pooling, PoolingStrategy.LAST)
                self.assertTrue(spec.auto_enable_embedding)
                self.assertTrue(spec.safe_disable_radix_cache)
                self.assertTrue(spec.safe_disable_chunked_prefill)


if __name__ == "__main__":
    unittest.main()
