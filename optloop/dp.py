"""Exact latency-budgeted Markov dynamic programming for OptLoop.

Unified action space A = {0} U K_train:
  - a_i = 0: skip the denoiser at step i and reuse the cached guided velocity
             from the most recent active anchor (cost c(0), lag r >= 1).
  - a_i = k > 0: execute k shared-block loop iterations at step i (cost c(k))
                 and refresh the velocity cache.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DPResult:
    """Solution returned by the exact Markov dynamic program."""

    schedule: list[int]
    objective: float
    used_budget: int
    budget: int
    allowed_actions: tuple[int, ...]
    max_run: int

    @property
    def active_steps(self) -> int:
        return sum(1 for a in self.schedule if a > 0)

    @property
    def total_loops(self) -> int:
        return sum(self.schedule)

    @property
    def action_counts(self) -> dict[int, int]:
        max_k = max(self.allowed_actions) if self.allowed_actions else 0
        return {k: self.schedule.count(k) for k in range(max_k + 1)}

    @property
    def is_mixed_depth(self) -> bool:
        active_depths = {a for a in self.schedule if a > 0}
        return len(active_depths) > 1


def fit_fixed_overhead(step_ms: Mapping[int, float] | Sequence[float]) -> float:
    """Fit architectural fixed overhead c_fix via constrained least squares.

    Models relative step latency as:
        c(k) / c(K_max) = c_fix + (1 - c_fix) * (k / K_max),   k = 1..K_max.

    Args:
        step_ms: Either a mapping {1: ms_1, ..., K_max: ms_K} (optional key 0 ignored)
            or a sequence [ms_1, ..., ms_K] of positive latencies for k = 1..K_max.

    Returns:
        Fitted fixed overhead fraction c_fix.
    """
    if isinstance(step_ms, Mapping):
        keys = sorted(int(k) for k in step_ms if int(k) > 0)
        if not keys or keys != list(range(1, len(keys) + 1)):
            raise ValueError(f"Expected contiguous positive keys 1..K_max, got {keys}")
        vals = np.array([float(step_ms[k]) for k in keys], dtype=np.float64)
    else:
        vals = np.asarray(step_ms, dtype=np.float64)
        if vals.ndim != 1 or len(vals) < 2:
            raise ValueError("step_ms sequence must be 1D with at least 2 depths (k=1..K_max)")

    if np.any(vals <= 0):
        raise ValueError("Active step latencies must be strictly positive")

    k_max = len(vals)
    ks = np.arange(1, k_max + 1, dtype=np.float64) / float(k_max)
    ratios = vals / vals[-1]
    x = 1.0 - ks
    y = ratios - ks
    denom = float(np.dot(x, x))
    if denom <= 0.0:
        raise ValueError("Cannot fit c_fix with K_max < 2")
    return float(np.dot(x, y) / denom)


def quantize_latencies(
    step_ms: Mapping[int, float] | Sequence[float],
    full_step_units: int = 100,
) -> list[int]:
    """Quantize measured step latencies to integer DP costs [0, c(1), ..., c(K_max)].

    Full depth K_max is mapped to ``full_step_units`` (default 100 = 1% resolution).
    """
    if full_step_units <= 0:
        raise ValueError("full_step_units must be positive")
    if isinstance(step_ms, Mapping):
        keys = sorted(int(k) for k in step_ms if int(k) > 0)
        if not keys or keys != list(range(1, len(keys) + 1)):
            raise ValueError(f"Expected contiguous positive keys 1..K_max, got {keys}")
        vals = [float(step_ms[k]) for k in keys]
        c0_ms = float(step_ms.get(0, 0.0))
    else:
        vals = [float(v) for v in step_ms]
        c0_ms = 0.0

    if not vals or any(v <= 0.0 for v in vals):
        raise ValueError("Active step latencies must be strictly positive")
    c_max = vals[-1]
    c0 = int(round(full_step_units * c0_ms / c_max)) if c0_ms > 0.0 else 0
    return [c0] + [int(round(full_step_units * v / c_max)) for v in vals]


def uniform_weights(steps: int) -> np.ndarray:
    """Default uniform weights alpha_i = 1 (proportional to dt_i on a uniform grid)."""
    return np.ones(steps, dtype=np.float64)


def lipschitz_weights(steps: int, lipschitz: float) -> np.ndarray:
    """Schedule-independent discrete ODE bound weights w_i = (1 + L * dt)^(T - 1 - i)."""
    dt = 1.0 / float(steps)
    return np.array([(1.0 + lipschitz * dt) ** (steps - 1 - i) for i in range(steps)], dtype=np.float64)


def prediction_weights(steps: int, min_sigma: float = 0.05) -> np.ndarray:
    """Clean-prediction reweighting alpha_i = max(1 - t_{i-1}, min_sigma)."""
    ts = np.linspace(0.0, 1.0, steps + 1)
    return np.array([max(1.0 - float(ts[i]), min_sigma) for i in range(steps)], dtype=np.float64)


def min_feasible_budget(
    steps: int,
    step_costs: Sequence[int],
    allowed_actions: Sequence[int],
    max_run: int,
) -> int:
    """Return the exact minimum quantized budget needed for a feasible schedule."""
    active_ks = [int(k) for k in allowed_actions if int(k) > 0]
    if not active_ks:
        raise ValueError("allowed_actions must include at least one active depth k > 0")
    allow_cache = 0 in allowed_actions
    eff_run = max_run if allow_cache else 0
    min_active_steps = math.ceil(steps / float(eff_run + 1))
    min_active_cost = min(int(step_costs[k]) for k in active_ks)
    skip_steps = steps - min_active_steps
    return min_active_steps * min_active_cost + skip_steps * int(step_costs[0])


def solve_joint_markov_dp(
    e_act: np.ndarray,
    e_cache: np.ndarray | None,
    step_costs: Sequence[int],
    budget: int,
    allowed_actions: Sequence[int] | None = None,
    step_weights: np.ndarray | None = None,
    max_run: int = 35,
) -> DPResult:
    """Solve OptLoop's exact latency-budgeted Markov dynamic program.

    Minimizes:
        sum_{i=0}^{T-1} w_i * e_i(a_i, run_i, k_last)
    subject to:
        sum_{i=0}^{T-1} step_costs[a_i] <= budget,
        a_0 > 0,  a_i in allowed_actions,  consecutive skips <= max_run.

    Complexity: O(T * (budget + 1) * (R + 1) * K).

    Args:
        e_act: Array of shape ``[T, K_max]`` giving active truncation errors
            ``e_act[i, k - 1] = E[||v_i(k) - v_i(K_max)||_2]``.
        e_cache: Array of shape ``[T, R_prof, K_max]`` giving Markov cache-reuse
            errors ``e_cache[i, delta - 1, k_last - 1]`` for lag ``delta >= 1``.
            May be ``None`` if ``0`` is not in ``allowed_actions``.
        step_costs: Integer costs ``[c(0), c(1), ..., c(K_max)]``.
        budget: Maximum total quantized latency units.
        allowed_actions: Subset of ``[0, 1, ..., K_max]``. Defaults to all actions
            ``[0, 1, ..., K_max]`` when ``e_cache`` is provided, else ``[1, ..., K_max]``.
        step_weights: Optional nonnegative weights of shape ``[T]`` (default all ones).
        max_run: Maximum allowed consecutive skipped steps ``R_max``.

    Returns:
        ``DPResult`` containing the globally optimal static schedule for the
        calibrated Markov surrogate.
    """
    e_act = np.asarray(e_act, dtype=np.float64)
    if e_act.ndim != 2:
        raise ValueError(f"e_act must have shape [T, K_max], got {e_act.shape}")
    steps, k_max = e_act.shape

    if len(step_costs) != k_max + 1:
        raise ValueError(f"step_costs must have length K_max + 1 = {k_max + 1}, got {len(step_costs)}")
    costs = [int(c) for c in step_costs]
    if any(c < 0 for c in costs):
        raise ValueError(f"step_costs must be nonnegative, got {costs}")
    if budget < 0:
        raise ValueError(f"budget must be nonnegative, got {budget}")

    if allowed_actions is None:
        actions = list(range(0, k_max + 1)) if e_cache is not None else list(range(1, k_max + 1))
    else:
        actions = sorted({int(a) for a in allowed_actions})

    if any(a < 0 or a > k_max for a in actions):
        raise ValueError(f"allowed_actions out of range [0, {k_max}]: {actions}")

    active_ks = [k for k in actions if k > 0]
    if not active_ks:
        raise ValueError("allowed_actions must contain at least one active depth k > 0")
    allow_cache = 0 in actions

    if allow_cache:
        if e_cache is None:
            raise ValueError("e_cache is required when action 0 (step skipping) is allowed")
        e_cache_arr = np.asarray(e_cache, dtype=np.float64)
        if e_cache_arr.ndim != 3 or e_cache_arr.shape[0] != steps or e_cache_arr.shape[2] != k_max:
            raise ValueError(
                f"e_cache must have shape [T={steps}, R_prof, K_max={k_max}], got {e_cache_arr.shape}"
            )
        eff_run = min(int(max_run), e_cache_arr.shape[1])
        if eff_run < 0:
            raise ValueError(f"max_run must be nonnegative, got {max_run}")
    else:
        e_cache_arr = None
        eff_run = 0

    w = uniform_weights(steps) if step_weights is None else np.asarray(step_weights, dtype=np.float64)
    if w.shape != (steps,):
        raise ValueError(f"step_weights must have shape ({steps},), got {w.shape}")

    c0 = costs[0]
    inf = 1e30
    dp = np.full((budget + 1, eff_run + 1, k_max), inf, dtype=np.float64)
    ptr_prev_r = np.full((steps, budget + 1, eff_run + 1, k_max), -1, dtype=np.int16)
    ptr_prev_kl = np.full((steps, budget + 1, eff_run + 1, k_max), -1, dtype=np.int16)

    # Step 0 must be active.
    for k in active_ks:
        ck = costs[k]
        if ck <= budget:
            dp[ck, 0, k - 1] = w[0] * e_act[0, k - 1]

    budget_indices = np.arange(budget + 1)
    k_indices = np.arange(k_max, dtype=np.int16)[None, :]

    for i in range(1, steps):
        new_dp = np.full((budget + 1, eff_run + 1, k_max), inf, dtype=np.float64)

        # Shared predecessor minimum over (r', k_last') for every spend b.
        flat_dp = dp.reshape(budget + 1, (eff_run + 1) * k_max)
        best_flat_idx = np.argmin(flat_dp, axis=1)
        best_prev_val = flat_dp[budget_indices, best_flat_idx]
        best_prev_r = (best_flat_idx // k_max).astype(np.int16)
        best_prev_kl = (best_flat_idx % k_max).astype(np.int16)

        for k in active_ks:
            ck = costs[k]
            if ck > budget:
                continue
            cand = best_prev_val[: budget + 1 - ck] + w[i] * e_act[i, k - 1]
            new_dp[ck:, 0, k - 1] = cand
            ptr_prev_r[i, ck:, 0, k - 1] = best_prev_r[: budget + 1 - ck]
            ptr_prev_kl[i, ck:, 0, k - 1] = best_prev_kl[: budget + 1 - ck]

        if allow_cache and eff_run > 0:
            assert e_cache_arr is not None
            for r in range(1, eff_run + 1):
                err_vec = w[i] * e_cache_arr[i, r - 1, :]
                if c0 == 0:
                    new_dp[:, r, :] = dp[:, r - 1, :] + err_vec[None, :]
                    ptr_prev_r[i, :, r, :] = r - 1
                    ptr_prev_kl[i, :, r, :] = k_indices
                elif c0 <= budget:
                    new_dp[c0:, r, :] = dp[: budget + 1 - c0, r - 1, :] + err_vec[None, :]
                    ptr_prev_r[i, c0:, r, :] = r - 1
                    ptr_prev_kl[i, c0:, r, :] = k_indices

        dp = new_dp

    flat_end = dp.reshape(-1)
    best_idx = int(np.argmin(flat_end))
    best_val = float(flat_end[best_idx])
    if not np.isfinite(best_val) or best_val >= inf * 0.5:
        req = min_feasible_budget(steps, costs, actions, eff_run)
        raise ValueError(
            f"Infeasible DP budget={budget} (minimum feasible budget is {req}) "
            f"for T={steps}, max_run={eff_run}, allowed_actions={actions}, step_costs={costs}"
        )

    stride = (eff_run + 1) * k_max
    b_cur = best_idx // stride
    rem = best_idx % stride
    r_cur = rem // k_max
    kl_cur = rem % k_max
    used_budget = int(b_cur)

    schedule = [0] * steps
    for i in range(steps - 1, -1, -1):
        if r_cur == 0:
            action = kl_cur + 1
            ck = costs[action]
        else:
            action = 0
            ck = c0
        schedule[i] = int(action)
        if i > 0:
            pr = int(ptr_prev_r[i, b_cur, r_cur, kl_cur])
            pkl = int(ptr_prev_kl[i, b_cur, r_cur, kl_cur])
            b_cur -= ck
            r_cur = pr
            kl_cur = pkl

    return DPResult(
        schedule=schedule,
        objective=best_val,
        used_budget=used_budget,
        budget=int(budget),
        allowed_actions=tuple(actions),
        max_run=eff_run,
    )


def solve_step_only_dp(
    e_act: np.ndarray,
    e_cache: np.ndarray,
    step_costs: Sequence[int],
    budget: int,
    step_weights: np.ndarray | None = None,
    max_run: int = 35,
) -> DPResult:
    """Special case A = {0, K_max}: exact non-uniform step-skipping DP."""
    k_max = np.asarray(e_act).shape[1]
    return solve_joint_markov_dp(
        e_act=e_act,
        e_cache=e_cache,
        step_costs=step_costs,
        budget=budget,
        allowed_actions=[0, k_max],
        step_weights=step_weights,
        max_run=max_run,
    )


def solve_loop_only_dp(
    e_act: np.ndarray,
    step_costs: Sequence[int],
    budget: int,
    step_weights: np.ndarray | None = None,
) -> DPResult:
    """Special case A = K_train: exact fixed-grid loop-only multiple-choice knapsack DP."""
    k_max = np.asarray(e_act).shape[1]
    return solve_joint_markov_dp(
        e_act=e_act,
        e_cache=None,
        step_costs=step_costs,
        budget=budget,
        allowed_actions=list(range(1, k_max + 1)),
        step_weights=step_weights,
        max_run=0,
    )


def solve_budget_frontier(
    e_act: np.ndarray,
    e_cache: np.ndarray,
    step_costs: Sequence[int],
    allowed_depths: Sequence[int],
    max_budget: int,
    step_weights: np.ndarray | None = None,
    max_run: int | None = None,
) -> np.ndarray:
    """Compute optimal objective values simultaneously for all integer caps 0..max_budget.

    Assumes ``step_costs[0] == 0``. Useful for phase-regime and discrete-slack audits.

    Returns:
        Array ``frontier`` of shape ``[max_budget + 1]`` where ``frontier[b]`` is the
        minimum calibrated surrogate objective achievable with total latency ``<= b``
        (``np.inf`` for infeasible budgets).
    """
    e_act = np.asarray(e_act, dtype=np.float64)
    e_cache = np.asarray(e_cache, dtype=np.float64)
    steps, _ = e_act.shape
    costs = [int(c) for c in step_costs]
    if costs[0] != 0:
        raise ValueError("solve_budget_frontier requires step_costs[0] == 0")

    depths = [int(k) for k in allowed_depths]
    idx = np.asarray(depths, dtype=np.int64) - 1
    eff_run = e_cache.shape[1] if max_run is None else min(int(max_run), e_cache.shape[1])
    w = uniform_weights(steps) if step_weights is None else np.asarray(step_weights, dtype=np.float64)

    state = np.full((eff_run + 1, len(depths), max_budget + 1), np.inf, dtype=np.float64)
    for col, k in enumerate(depths):
        ck = costs[k]
        if ck <= max_budget:
            state[0, col, ck] = w[0] * e_act[0, k - 1]

    for t in range(1, steps):
        best = state.min(axis=(0, 1))
        if eff_run > 0:
            state[1:] = state[:-1] + (w[t] * e_cache[t, :eff_run, :][:, idx, None])
        state[0] = np.inf
        for col, k in enumerate(depths):
            ck = costs[k]
            if ck <= max_budget:
                state[0, col, ck:] = best[: max_budget + 1 - ck] + w[t] * e_act[t, k - 1]

    return np.minimum.accumulate(state.min(axis=(0, 1)))
