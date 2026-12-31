"""Static O(1) schedule container and probe-free scheduled Euler inference."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .dp import DPResult


@dataclass(frozen=True)
class OptLoopSchedule:
    """Serializable static OptLoop schedule a*[0..T-1] in {0} U K_train."""

    backbone: str
    schedule: list[int]
    budget: int | None = None
    used_budget: int | None = None
    latency_fraction: float | None = None
    objective: float | None = None
    int_costs: list[int] | None = None
    max_run: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.schedule:
            raise ValueError("schedule must be non-empty")
        if int(self.schedule[0]) <= 0:
            raise ValueError(f"Step 0 must be active (a[0] > 0), got {self.schedule[0]}")

    @property
    def steps(self) -> int:
        return len(self.schedule)

    @property
    def active_steps(self) -> int:
        return sum(1 for a in self.schedule if a > 0)

    @property
    def action_counts(self) -> dict[int, int]:
        max_k = max(self.schedule)
        return {k: self.schedule.count(k) for k in range(max_k + 1)}

    @classmethod
    def from_dp_result(
        cls,
        backbone: str,
        result: DPResult,
        *,
        int_costs: Sequence[int] | None = None,
        latency_fraction: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "OptLoopSchedule":
        return cls(
            backbone=backbone,
            schedule=list(result.schedule),
            budget=result.budget,
            used_budget=result.used_budget,
            latency_fraction=latency_fraction,
            objective=result.objective,
            int_costs=list(int_costs) if int_costs is not None else None,
            max_run=result.max_run,
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "backbone": self.backbone,
            "steps": self.steps,
            "active_steps": self.active_steps,
            "action_counts": {str(k): v for k, v in self.action_counts.items()},
            "budget": self.budget,
            "used_budget": self.used_budget,
            "latency_fraction": self.latency_fraction,
            "objective": self.objective,
            "int_costs": self.int_costs,
            "max_run": self.max_run,
            "schedule": self.schedule,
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
    def from_dict(cls, data: dict[str, Any]) -> "OptLoopSchedule":
        return cls(
            backbone=str(data.get("backbone", "unknown")),
            schedule=[int(a) for a in data["schedule"]],
            budget=int(data["budget"]) if data.get("budget") is not None else None,
            used_budget=int(data["used_budget"]) if data.get("used_budget") is not None else None,
            latency_fraction=float(data["latency_fraction"]) if data.get("latency_fraction") is not None else None,
            objective=float(data["objective"]) if data.get("objective") is not None else None,
            int_costs=[int(c) for c in data["int_costs"]] if data.get("int_costs") is not None else None,
            max_run=int(data["max_run"]) if data.get("max_run") is not None else None,
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "OptLoopSchedule":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def euler_sample_with_schedule(
    x0: Any,
    schedule: Sequence[int] | OptLoopSchedule,
    velocity_fn: Callable[[Any, int, float, int], Any],
    *,
    timesteps: Sequence[float] | None = None,
) -> Any:
    """Execute a static OptLoop schedule with O(1) lookup and zero online probes.

    At step ``i``:
      - If ``schedule[i] == 0``, reuse the cached guided velocity from the last
        active step without calling the denoiser.
      - If ``schedule[i] == k > 0``, evaluate ``velocity_fn(x, i, t_i, k)`` and
        refresh the velocity cache.
      - Advance ``x = x + (t_{i+1} - t_i) * v``.

    Args:
        x0: Initial noisy state tensor.
        schedule: Integer sequence ``a[0..T-1]`` with ``a[0] > 0``.
        velocity_fn: Callable ``(x, step_idx, t_cur, k) -> guided_velocity``.
        timesteps: Optional grid ``t_0, ..., t_T`` of length ``T + 1``.
            Defaults to uniform ``[0, 1]`` grid.

    Returns:
        Final state ``x_T``.
    """
    import torch

    seq = schedule.schedule if isinstance(schedule, OptLoopSchedule) else [int(a) for a in schedule]
    steps = len(seq)
    if steps == 0:
        raise ValueError("schedule must be non-empty")
    if seq[0] <= 0:
        raise ValueError("Cannot skip step 0: first schedule entry must be active (k > 0)")

    if timesteps is None:
        ts = [i / float(steps) for i in range(steps + 1)]
    else:
        ts = [float(t) for t in timesteps]
        if len(ts) != steps + 1:
            raise ValueError(f"timesteps must have length T + 1 = {steps + 1}, got {len(ts)}")

    x = x0.clone()
    v_cached = None
    with torch.inference_mode():
        for i, k in enumerate(seq):
            t0, t1 = ts[i], ts[i + 1]
            if k == 0:
                if v_cached is None:
                    raise RuntimeError("Velocity cache is empty on skipped step")
                v = v_cached
            else:
                v = velocity_fn(x, i, t0, k)
                v_cached = v
            x = x + v * (t1 - t0)
    return x
