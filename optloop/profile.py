"""Calibration profile container, hardware latency benchmarking, and velocity profiling."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .dp import fit_fixed_overhead, quantize_latencies


@dataclass
class OptLoopProfile:
    """Calibrated error tables and measured hardware step latencies for one backbone."""

    backbone: str
    steps: int
    k_max: int
    max_run: int
    e_act: np.ndarray
    e_cache: np.ndarray
    int_costs: list[int]
    step_ms: dict[int, float] = field(default_factory=dict)
    c_fix: float | None = None
    num_prompts: int = 0
    profiling_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.e_act = np.asarray(self.e_act, dtype=np.float64)
        self.e_cache = np.asarray(self.e_cache, dtype=np.float64)
        self.int_costs = [int(c) for c in self.int_costs]
        self.step_ms = {int(k): float(v) for k, v in self.step_ms.items()}
        if self.e_act.shape != (self.steps, self.k_max):
            raise ValueError(f"Expected e_act shape {(self.steps, self.k_max)}, got {self.e_act.shape}")
        if self.e_cache.shape != (self.steps, self.max_run, self.k_max):
            raise ValueError(
                f"Expected e_cache shape {(self.steps, self.max_run, self.k_max)}, got {self.e_cache.shape}"
            )
        if len(self.int_costs) != self.k_max + 1:
            raise ValueError(f"Expected int_costs length {self.k_max + 1}, got {len(self.int_costs)}")
        if self.c_fix is None and all(k in self.step_ms for k in range(1, self.k_max + 1)):
            self.c_fix = fit_fixed_overhead(self.step_ms)

    def budget_from_fraction(self, latency_fraction: float) -> int:
        """Convert a target latency fraction rho in (0, 1] into integer DP units."""
        if not (0.0 < latency_fraction <= 1.0):
            raise ValueError(f"latency_fraction must be in (0, 1], got {latency_fraction}")
        return int(math.floor(self.int_costs[self.k_max] * self.steps * latency_fraction + 1e-9))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "backbone": self.backbone,
            "steps": self.steps,
            "k_max": self.k_max,
            "max_run": self.max_run,
            "num_prompts": self.num_prompts,
            "int_costs": self.int_costs,
            "step_ms": {str(k): v for k, v in sorted(self.step_ms.items())},
            "c_fix": self.c_fix,
            "profiling_seconds": self.profiling_seconds,
            "e_act": self.e_act.tolist(),
            "e_cache": self.e_cache.tolist(),
        }
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptLoopProfile":
        e_act = np.asarray(data["e_act"], dtype=np.float64)
        e_cache = np.asarray(data["e_cache"], dtype=np.float64)
        steps = int(data.get("steps", e_act.shape[0]))
        k_max = int(data.get("k_max", e_act.shape[1]))
        max_run = int(data.get("max_run", e_cache.shape[1]))
        raw_step_ms = data.get("step_ms") or data.get("step_ms_bs1") or {}
        step_ms = {int(k): float(v) for k, v in raw_step_ms.items()}
        int_costs = data.get("int_costs")
        if int_costs is None:
            if not step_ms:
                raise ValueError("Profile must provide either int_costs or step_ms")
            int_costs = quantize_latencies(step_ms)
        return cls(
            backbone=str(data.get("backbone", "unknown")),
            steps=steps,
            k_max=k_max,
            max_run=max_run,
            e_act=e_act,
            e_cache=e_cache,
            int_costs=[int(c) for c in int_costs],
            step_ms=step_ms,
            c_fix=float(data["c_fix"]) if data.get("c_fix") is not None else None,
            num_prompts=int(data.get("num_prompts", 0)),
            profiling_seconds=(
                float(data["profiling_seconds"])
                if data.get("profiling_seconds") is not None
                else (float(data["elapsed_s"]) if data.get("elapsed_s") is not None else None)
            ),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "OptLoopProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _sync_device(device: Any) -> None:
    import torch

    if isinstance(device, torch.device) and device.type == "cuda":
        torch.cuda.synchronize(device)
    elif isinstance(device, str) and device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def measure_step_latencies(
    run_step_fn: Callable[[int], Any],
    k_max: int,
    *,
    warmup: int = 10,
    iters: int = 60,
    batch_size: int = 1,
    device: Any = "cuda",
) -> dict[int, float]:
    """Measure per-step hardware latency c(k) in milliseconds per sample for k = 1..k_max.

    Args:
        run_step_fn: Callable executing one denoiser step at depth ``k``.
        k_max: Maximum loop count.
        warmup: Warmup iterations at full depth before timing.
        iters: Timed iterations per loop depth.
        batch_size: Batch size processed by ``run_step_fn`` (returned ms is per sample).
        device: Torch device used for synchronization.
    """
    import torch

    with torch.inference_mode():
        for _ in range(warmup):
            run_step_fn(k_max)
        _sync_device(device)

        ms: dict[int, float] = {0: 0.0}
        for k in range(1, k_max + 1):
            _sync_device(device)
            t0 = time.perf_counter()
            for _ in range(iters):
                run_step_fn(k)
            _sync_device(device)
            ms[k] = 1000.0 * (time.perf_counter() - t0) / float(iters * batch_size)
    return ms


def profile_velocity_tables(
    init_rollout_fn: Callable[[int], tuple[Any, Any]],
    step_velocities_fn: Callable[[Any, int, Any], Sequence[Any]],
    advance_state_fn: Callable[[Any, Any, int, Any], Any],
    *,
    num_prompts: int,
    steps: int,
    k_max: int,
    max_run: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Collect active truncation errors e_act and Markov cache errors e_cache.

    Supports both single-pass profiling (``step_velocities_fn`` decodes all
    ``k = 1..k_max`` in one forward pass) and multi-pass profiling (looping over
    ``k = 1..k_max`` inside ``step_velocities_fn``).

    Args:
        init_rollout_fn: Given calibration prompt index ``m``, returns ``(x0, ctx)``.
        step_velocities_fn: Given ``(x, step_idx, ctx)``, returns sequence
            ``[v(1), ..., v(k_max)]`` of guided velocities (or model predictions)
            as float tensors along the full-depth reference trajectory.
        advance_state_fn: Given ``(x, v_full, step_idx, ctx)``, advances the
            reference trajectory state to step ``step_idx + 1``.
        num_prompts: Number of unlabeled calibration prompts ``M``.
        steps: Total reference denoising steps ``T``.
        k_max: Maximum loop count ``K_max``.
        max_run: Ring buffer length ``R_max``.

    Returns:
        Tuple ``(e_act, e_cache, elapsed_seconds)``.
    """
    import torch

    if num_prompts <= 0:
        raise ValueError("num_prompts must be positive")
    e_act = np.zeros((steps, k_max), dtype=np.float64)
    e_cache = np.zeros((steps, max_run, k_max), dtype=np.float64)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for m in range(num_prompts):
            x, ctx = init_rollout_fn(m)
            hist: list[list[torch.Tensor]] = []
            for i in range(steps):
                vs = [v.float() for v in step_velocities_fn(x, i, ctx)]
                if len(vs) != k_max:
                    raise ValueError(f"Expected {k_max} velocities at step {i}, got {len(vs)}")
                v_full = vs[-1]

                for k_idx in range(k_max - 1):
                    e_act[i, k_idx] += float((vs[k_idx] - v_full).norm()) / float(num_prompts)

                for delta in range(1, min(i, max_run) + 1):
                    prev_vs = hist[-delta]
                    for kl in range(k_max):
                        e_cache[i, delta - 1, kl] += float((prev_vs[kl] - v_full).norm()) / float(num_prompts)

                hist.append(vs)
                if len(hist) > max_run:
                    hist.pop(0)
                x = advance_state_fn(x, v_full, i, ctx)

    elapsed = time.perf_counter() - t0
    return e_act, e_cache, elapsed
