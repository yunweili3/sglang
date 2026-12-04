"""Beam search scores beams on the raw log-probabilities, so a request whose
sampling params rewrite the logits is refused instead of silently ignoring them."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBeamLogitParamValidation(CustomTestCase):
    def _validate(self, custom_logit_processor=None, **sampling_params):
        coordinator = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            dllm_enabled=False,
            model_config=SimpleNamespace(is_encoder_decoder=False, vocab_size=1000),
            tree_cache=SimpleNamespace(
                supports_swa=lambda: False, supports_mamba=lambda: False
            ),
            trie_constraint=None,
            # One slot fewer than the beam needs: a request that passes the
            # param checks is refused by the next check, before a group is built.
            req_to_token_pool=SimpleNamespace(size=2),
        )
        req = SimpleNamespace(
            sampling_params=SamplingParams(beam_width=3, **sampling_params),
            session_id=None,
            lora_id=None,
            custom_logit_processor=custom_logit_processor,
        )
        recv_req = SimpleNamespace(
            session_params=None,
            return_logprob=False,
            return_hidden_states=False,
            return_sampling_mask=False,
            return_routed_experts=False,
        )
        with get_context().override_server_args(page_size=1):
            return BeamCoordinator.validate_and_init(coordinator, req, recv_req)

    def test_params_that_rewrite_logits_are_refused(self):
        for kwargs, name in (
            (dict(logit_bias={"7": -100.0}), "logit_bias"),
            (dict(repetition_penalty=1.3), "repetition_penalty"),
            (dict(frequency_penalty=0.5), "frequency_penalty"),
            (dict(presence_penalty=-0.5), "presence_penalty"),
            (dict(custom_logit_processor="serialized"), "custom logit processors"),
        ):
            with self.subTest(name=name):
                error = self._validate(**kwargs)
                self.assertIn("does not support", error)
                self.assertIn(name, error)

    def test_neutral_params_pass_the_check(self):
        error = self._validate(
            repetition_penalty=1.0, frequency_penalty=0.0, presence_penalty=0.0
        )
        self.assertIn("req-to-token slots", error)


if __name__ == "__main__":
    unittest.main()
