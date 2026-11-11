"""Regression for DFLASH aux-hidden capture on mHC models.

GLM-5.3-Flash runs with mhc=True. Its MHC boundary folds the residual
into the widened hidden state and returns residual=None, so CUDA-graph
capture used to crash on `hidden_states + residual`. DFLASH also has to
contract that widened state back to the draft hidden size; skipping the
contract is a silent shape/quality bug the crash-guard alone would miss.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.moe import MoeA2ABackend
from sglang.srt.models import glm5_next
from sglang.srt.models.glm5_next import Glm5NextModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestGlm5NextDflashCapture(CustomTestCase):
    def test_megamoe_aux_capture_uses_full_attention_tp_rows(self):
        config = SimpleNamespace(
            pad_token_id=0,
            vocab_size=16,
            first_k_dense_replace=0,
            num_hidden_layers=0,
        )
        parallel = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False, is_last_rank=False)
        )
        for backend, gathers in (
            (MoeA2ABackend.NONE, False),
            (MoeA2ABackend.DEEPEP, True),
            (MoeA2ABackend.MEGAMOE, True),
        ):
            with (
                self.subTest(backend=backend),
                patch.object(glm5_next, "get_parallel", return_value=parallel),
                patch.object(glm5_next, "make_pp_layers", return_value=([], 0, 0)),
                patch.object(glm5_next, "get_moe_a2a_backend", return_value=backend),
                patch.object(glm5_next, "_is_cuda", False),
                patch.object(glm5_next, "_use_aiter_gfx95", False),
            ):
                model = Glm5NextModel(config)
                self.assertEqual(model.enable_a2a_moe, gathers)

    def test_dflash_contracts_mhc_hidden_state_without_residual(self):
        model = Glm5NextModel.__new__(Glm5NextModel)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(mhc=True, hc_mult=4)
        model.dflash_capture = True

        hidden_states = torch.arange(24, dtype=torch.float32).reshape(2, 12)

        captured = ResidualStream().snapshot(hidden_states)
        actual = model._prepare_aux_hidden_state(captured)
        expected = hidden_states.unflatten(-1, (4, -1)).mean(dim=-2)

        torch.testing.assert_close(actual, expected)
        self.assertEqual(tuple(actual.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
