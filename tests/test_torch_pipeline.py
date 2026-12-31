"""Mock PyTorch end-to-end tests for profiling, latency measurement, and static sampling."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from optloop import solve_joint_markov_dp
from optloop.backbones.looped_dit import profile_looped_dit, sample_looped_dit
from optloop.profile import measure_step_latencies, profile_velocity_tables
from optloop.sampler import euler_sample_with_schedule


if HAS_TORCH:

    class _MockEncoder:
        def tokenize(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
            b = len(prompts)
            ids = torch.arange(b * 4, dtype=torch.long).view(b, 4)
            mask = torch.ones(b, 4, dtype=torch.long)
            return ids, mask

        def encode(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return ids.float().unsqueeze(-1).expand(-1, -1, 8) * 0.01

    class _MockLoopedDiT(nn.Module):
        def __init__(self, k_max: int = 4) -> None:
            super().__init__()
            self.k_max = k_max
            self.scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        def forward(
            self,
            x: torch.Tensor,
            text: torch.Tensor,
            mask: torch.Tensor,
            *,
            num_loops: int | None = None,
            exit_loops: tuple[int, ...] | None = None,
        ):
            target_k = self.k_max if num_loops is None else int(num_loops)
            cond = text.mean(dim=(1, 2)).view(-1, 1, 1, 1) * mask.float().mean(dim=1).view(-1, 1, 1, 1)
            h = x
            exits = {}
            for k in range(1, target_k + 1):
                h = h * 0.9 + self.scale * cond + 0.05 / float(k)
                if exit_loops is not None and k in exit_loops:
                    exits[k] = h
            if exit_loops is not None:
                return h, exits
            return h


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestTorchPipeline(unittest.TestCase):
    def test_generic_profile_and_scheduled_euler(self) -> None:
        steps, k_max, max_run = 6, 3, 3
        ts = [i / float(steps) for i in range(steps + 1)]

        def init_fn(m: int):
            gen = torch.Generator().manual_seed(m)
            return torch.randn(1, 2, 4, 4, generator=gen), None

        def step_vs(x: torch.Tensor, i: int, _ctx):
            base = -0.5 * x + float(i) * 0.1
            return [base + (k_max - k) * 0.2 for k in range(1, k_max + 1)]

        def advance(x: torch.Tensor, v_full: torch.Tensor, i: int, _ctx):
            return x + (ts[i + 1] - ts[i]) * v_full

        e_act, e_cache, elapsed = profile_velocity_tables(
            init_fn, step_vs, advance, num_prompts=2, steps=steps, k_max=k_max, max_run=max_run
        )
        self.assertEqual(e_act.shape, (steps, k_max))
        self.assertEqual(e_cache.shape, (steps, max_run, k_max))
        self.assertTrue(np.allclose(e_act[:, -1], 0.0))
        self.assertGreaterEqual(elapsed, 0.0)

        calls: list[int] = []

        def vel_fn(x: torch.Tensor, i: int, t0: float, k: int) -> torch.Tensor:
            calls.append(k)
            return -0.5 * x + float(i) * 0.1 + (k_max - k) * 0.2

        sched = [3, 0, 2, 0, 0, 3]
        x0 = torch.zeros(1, 2, 4, 4)
        out = euler_sample_with_schedule(x0, sched, vel_fn)
        self.assertEqual(out.shape, x0.shape)
        self.assertEqual(calls, [3, 2, 3])  # Skipped steps never call denoiser

    def test_measure_step_latencies_cpu(self) -> None:
        ms = measure_step_latencies(lambda k: torch.zeros(k, 8).sum(), k_max=3, warmup=1, iters=3, device="cpu")
        self.assertEqual(set(ms.keys()), {0, 1, 2, 3})
        self.assertEqual(ms[0], 0.0)
        for k in (1, 2, 3):
            self.assertGreaterEqual(ms[k], 0.0)

    def test_mock_looped_dit_profile_solve_sample(self) -> None:
        model = _MockLoopedDiT(k_max=4).eval()
        encoder = _MockEncoder()
        cfg = SimpleNamespace(image_size=8, noise_scale=1.0, prompt_length=4)

        prof = profile_looped_dit(
            model,
            encoder,
            cfg,
            prompts=["a red apple", "a blue cup"],
            steps=8,
            k_max=4,
            max_run=4,
            benchmark_iters=2,
        )
        self.assertEqual(prof.e_act.shape, (8, 4))
        self.assertEqual(prof.e_cache.shape, (8, 4, 4))

        res = solve_joint_markov_dp(
            prof.e_act, prof.e_cache, prof.int_costs, budget=400, allowed_actions=[0, 1, 2, 3, 4], max_run=4
        )
        imgs = sample_looped_dit(model, encoder, cfg, ["a green tree", "a cat"], res.schedule, seeds=[1, 2])
        self.assertEqual(tuple(imgs.shape), (2, 3, 8, 8))
        self.assertTrue(torch.isfinite(imgs).all())


if __name__ == "__main__":
    unittest.main()
