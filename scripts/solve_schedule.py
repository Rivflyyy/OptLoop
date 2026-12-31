#!/usr/bin/env python3
"""Solve an exact static OptLoop schedule from a calibrated profile JSON (CPU-only)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optloop import (  # noqa: E402
    OptLoopProfile,
    OptLoopSchedule,
    lipschitz_weights,
    prediction_weights,
    solve_joint_markov_dp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve exact OptLoop Markov DP schedule on CPU.")
    parser.add_argument("--profile", type=Path, required=True, help="Path to OptLoopProfile JSON.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--latency-pct", type=float, help="Target latency percentage in (0, 100], e.g. 15 or 6.")
    group.add_argument("--budget-units", type=int, help="Exact quantized latency budget in integer DP units.")
    parser.add_argument(
        "--mode",
        choices=("joint", "step-only", "loop-only"),
        default="joint",
        help="Action space: joint ({0..K}), step-only ({0, K}), or loop-only ({1..K}).",
    )
    parser.add_argument(
        "--weights",
        choices=("uniform", "pred", "lipschitz"),
        default="uniform",
        help="Step weighting scheme for the surrogate objective.",
    )
    parser.add_argument("--lipschitz", type=float, default=1.0, help="Lipschitz constant L when --weights lipschitz.")
    parser.add_argument("--max-run", type=int, default=None, help="Override maximum consecutive skips R_max.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output path for OptLoopSchedule JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = OptLoopProfile.load(args.profile)

    if args.budget_units is not None:
        budget = args.budget_units
        lat_frac = budget / float(profile.int_costs[profile.k_max] * profile.steps)
    else:
        lat_frac = args.latency_pct / 100.0
        budget = profile.budget_from_fraction(lat_frac)

    if args.mode == "joint":
        allowed = list(range(0, profile.k_max + 1))
        max_run = profile.max_run if args.max_run is None else args.max_run
    elif args.mode == "step-only":
        allowed = [0, profile.k_max]
        max_run = profile.max_run if args.max_run is None else args.max_run
    else:
        allowed = list(range(1, profile.k_max + 1))
        max_run = 0

    if args.weights == "uniform":
        weights = None
    elif args.weights == "pred":
        weights = prediction_weights(profile.steps)
    else:
        weights = lipschitz_weights(profile.steps, args.lipschitz)

    t0 = time.perf_counter()
    res = solve_joint_markov_dp(
        e_act=profile.e_act,
        e_cache=profile.e_cache if 0 in allowed else None,
        step_costs=profile.int_costs,
        budget=budget,
        allowed_actions=allowed,
        step_weights=weights,
        max_run=max_run,
    )
    elapsed_ms = 1000.0 * (time.perf_counter() - t0)

    print(f"Backbone     : {profile.backbone} (T={profile.steps}, K_max={profile.k_max}, c_fix={profile.c_fix:.3f})")
    print(f"Mode         : {args.mode} (allowed={list(res.allowed_actions)}, R_max={res.max_run}, weights={args.weights})")
    print(f"Budget       : {res.used_budget} / {res.budget} units ({100.0 * lat_frac:.2f}% cap)")
    print(f"Objective    : {res.objective:.4f} (solved in {elapsed_ms:.1f} ms)")
    print(f"Active steps : {res.active_steps} / {profile.steps} | Mixed depth: {res.is_mixed_depth}")
    print(f"Action counts: {res.action_counts}")
    print(f"Schedule     : {res.schedule}")

    if args.out is not None:
        sched = OptLoopSchedule.from_dp_result(
            profile.backbone,
            res,
            int_costs=profile.int_costs,
            latency_fraction=lat_frac,
            metadata={"mode": args.mode, "weights": args.weights},
        )
        sched.save(args.out)
        print(f"Saved schedule to {args.out}")


if __name__ == "__main__":
    main()
