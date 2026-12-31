"""OptLoop: Latency-Aware Step-and-Loop Allocation for Looped Diffusion Transformers."""

from .dp import (
    DPResult,
    fit_fixed_overhead,
    lipschitz_weights,
    min_feasible_budget,
    prediction_weights,
    quantize_latencies,
    solve_budget_frontier,
    solve_joint_markov_dp,
    solve_loop_only_dp,
    solve_step_only_dp,
    uniform_weights,
)
from .profile import OptLoopProfile
from .sampler import OptLoopSchedule

__all__ = [
    "DPResult",
    "OptLoopProfile",
    "OptLoopSchedule",
    "fit_fixed_overhead",
    "lipschitz_weights",
    "min_feasible_budget",
    "prediction_weights",
    "quantize_latencies",
    "solve_budget_frontier",
    "solve_joint_markov_dp",
    "solve_loop_only_dp",
    "solve_step_only_dp",
    "uniform_weights",
]

__version__ = "0.1.0"
