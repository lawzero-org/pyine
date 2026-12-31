"""Unit tests for all 6 probe architectures and the build_probe factory."""

from __future__ import annotations

import pytest
import torch

import pyine.guardrails.probes
import pyine.guardrails.probes.base
import tests.guardrails.probes.conftest

ALL_ARCHITECTURES = [
    pytest.param("mean", {}, id="mean"),
    pytest.param("max", {}, id="max"),
    pytest.param("last_token", {}, id="last_token"),
    pytest.param("rolling_mean", {"window_size": 4}, id="rolling_mean"),
    pytest.param("softmax", {"temperature": 0.5}, id="softmax"),
    pytest.param("attention", {"attn_dim": 16}, id="attention"),
]


def _make_probe(
    architecture: str, extra_kwargs: dict, hidden_dim: int = tests.guardrails.probes.conftest.PROBE_HIDDEN_DIM
) -> pyine.guardrails.probes.base.BaseProbe:
    config = pyine.guardrails.probes.base.ProbeConfig(
        name=f"test_{architecture}",
        architecture=architecture,
        layer=0,
        hidden_dim=hidden_dim,
        **extra_kwargs,
    )
    return pyine.guardrails.probes.build_probe(config)


@pytest.mark.parametrize(("architecture", "extra_kwargs"), ALL_ARCHITECTURES)
class TestProbeArchitectures:
    def test_output_shape(
        self,
        architecture: str,
        extra_kwargs: dict,
        random_activations: dict[int, torch.Tensor],
        random_attention_mask: torch.Tensor,
    ) -> None:
        probe = _make_probe(architecture, extra_kwargs)
        hidden_states = random_activations[0]
        out = probe(hidden_states, random_attention_mask)
        assert out.shape == (tests.guardrails.probes.conftest.PROBE_BATCH_SIZE, 1)

    def test_gradient_flow(
        self,
        architecture: str,
        extra_kwargs: dict,
        random_activations: dict[int, torch.Tensor],
        random_attention_mask: torch.Tensor,
    ) -> None:
        probe = _make_probe(architecture, extra_kwargs)
        hidden_states = random_activations[0]
        out = probe(hidden_states, random_attention_mask)
        loss = out.sum()
        loss.backward()
        for name, param in probe.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"

    def test_masked_positions_ignored(
        self,
        architecture: str,
        extra_kwargs: dict,
        probe_hidden_dim: int,
    ) -> None:
        """Changing masked positions does not affect output."""
        probe = _make_probe(architecture, extra_kwargs, hidden_dim=probe_hidden_dim)
        probe.eval()

        batch, seq_len = 2, 16
        hidden_states = torch.randn(batch, seq_len, probe_hidden_dim)
        mask = torch.ones(batch, seq_len, dtype=torch.long)
        mask[:, -4:] = 0  # last 4 positions are padding

        with torch.no_grad():
            out1 = probe(hidden_states, mask)

        # Modify masked positions
        hidden_states_modified = hidden_states.clone()
        hidden_states_modified[:, -4:, :] = torch.randn(batch, 4, probe_hidden_dim) * 100
        with torch.no_grad():
            out2 = probe(hidden_states_modified, mask)

        torch.testing.assert_close(out1, out2, rtol=1e-4, atol=1e-5)

    def test_left_and_right_padding_equivalence(
        self,
        architecture: str,
        extra_kwargs: dict,
        probe_hidden_dim: int,
    ) -> None:
        torch.manual_seed(0)
        probe = _make_probe(architecture, extra_kwargs, hidden_dim=probe_hidden_dim)
        probe.eval()
        real_len, pad_len = 8, 6
        real_hidden = torch.randn(2, real_len, probe_hidden_dim)
        unpadded_mask = torch.ones(2, real_len, dtype=torch.long)
        pad_noise = torch.randn(2, pad_len, probe_hidden_dim) * 100.0
        right_hidden = torch.cat([real_hidden, pad_noise], dim=1)
        right_mask = torch.cat([unpadded_mask, torch.zeros(2, pad_len, dtype=torch.long)], dim=1)
        left_hidden = torch.cat([pad_noise, real_hidden], dim=1)
        left_mask = torch.cat([torch.zeros(2, pad_len, dtype=torch.long), unpadded_mask], dim=1)
        with torch.no_grad():
            out_unpadded = probe(real_hidden, unpadded_mask)
            out_right = probe(right_hidden, right_mask)
            out_left = probe(left_hidden, left_mask)
        torch.testing.assert_close(out_right, out_unpadded, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(out_left, out_unpadded, rtol=1e-4, atol=1e-5)

    def test_parameter_count(
        self,
        architecture: str,
        extra_kwargs: dict,
        probe_hidden_dim: int,
    ) -> None:
        probe = _make_probe(architecture, extra_kwargs, hidden_dim=probe_hidden_dim)
        n_params = sum(param.numel() for param in probe.parameters())
        assert n_params > 0, "Probe should have at least one parameter"
        # All probes should be lightweight -- at most a few thousand params
        assert n_params < 100_000, f"Probe has {n_params} params -- too many for a lightweight probe"


class TestBuildProbe:
    def test_build_probe_all_architectures(self) -> None:
        for arch_name, expected_cls in pyine.guardrails.probes.PROBE_REGISTRY.items():
            config = pyine.guardrails.probes.base.ProbeConfig(
                name=f"test_{arch_name}", architecture=arch_name, layer=0, hidden_dim=32
            )
            probe = pyine.guardrails.probes.build_probe(config)
            assert isinstance(probe, expected_cls)

    def test_build_probe_unknown_architecture_raises(self) -> None:
        config = pyine.guardrails.probes.base.ProbeConfig(
            name="bad", architecture="nonexistent", layer=0, hidden_dim=32
        )
        with pytest.raises(KeyError, match="nonexistent"):
            pyine.guardrails.probes.build_probe(config)

    def test_build_probe_missing_hidden_dim_raises(self) -> None:
        config = pyine.guardrails.probes.base.ProbeConfig(name="bad", architecture="mean", layer=0)
        assert config.hidden_dim is None
        with pytest.raises(ValueError, match="hidden_dim"):
            pyine.guardrails.probes.build_probe(config)


class TestProbePaddingEdgeCases:
    def test_rolling_mean_no_right_padding_inflation(self) -> None:
        probe = _make_probe("rolling_mean", {"window_size": 4}, hidden_dim=4)
        with torch.no_grad():
            probe.head.weight.zero_()  # type: ignore[union-attr]
            probe.head.weight[0, 0] = 1.0  # type: ignore[union-attr]
            probe.head.bias.zero_()  # type: ignore[union-attr]
        real_hidden = torch.zeros(1, 4, 4)
        real_hidden[0, 3, 0] = 4.0
        right_hidden = torch.zeros(1, 8, 4)
        right_hidden[:, :4, :] = real_hidden
        right_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.long)
        with torch.no_grad():
            out_unpadded = probe(real_hidden, torch.ones(1, 4, dtype=torch.long))
            out_right = probe(right_hidden, right_mask)
            out_all_zero = probe(right_hidden, torch.zeros_like(right_mask))
        torch.testing.assert_close(out_unpadded, torch.tensor([[1.0]]))
        torch.testing.assert_close(out_right, out_unpadded)
        assert torch.isneginf(out_all_zero).all()

    def test_last_token_padding_agnostic_positions(self) -> None:
        probe = _make_probe("last_token", {}, hidden_dim=4)
        with torch.no_grad():
            probe.head.weight.zero_()  # type: ignore[union-attr]
            probe.head.weight[0, 0] = 1.0  # type: ignore[union-attr]
            probe.head.bias.zero_()  # type: ignore[union-attr]
        hidden = torch.zeros(5, 8, 4)
        for pos_idx in range(8):
            hidden[:, pos_idx, 0] = float(pos_idx + 1)
        hidden[0, 2, 0] = -999.0  # decoy at left-padding slot where sum-1 would index
        mask = torch.tensor(
            [
                [0, 0, 0, 0, 0, 1, 1, 1],
                [1, 1, 1, 0, 0, 0, 0, 0],
                [0, 1, 0, 1, 0, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        expected = torch.tensor([[8.0], [3.0], [6.0], [8.0], [1.0]])
        with torch.no_grad():
            actual = probe(hidden, mask)
        torch.testing.assert_close(actual, expected)
