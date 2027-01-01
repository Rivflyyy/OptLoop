#!/usr/bin/env python3
"""CPU-only operating-regime and discrete-slack analyzer for OptLoop profiles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optloop import OptLoopProfile, solve_budget_frontier  # noqa: E402


def synthetic_costs(c_fix: float, k_max: int, full_step_units: int = 100) -> list[int]:
    return [0] + [
        int(round(full_step_units * (c_fix + (1.0 - c_fix) * (k / float(k_max)))))
        for k in range(1, k_max + 1)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze step-only vs mixed-depth operating regimes on CPU.")
    parser.add_argument(
        "--profile",
        type=Path,
        default=ROOT / "profiles/looped_dit_b16_t100_r35.json",
        help="Path to OptLoopProfile JSON.",
    )
    parser.add_argument("--min-pct", type=int, default=10, help="Lower latency %% for integer-cap sweep.")
    parser.add_argument("--max-pct", type=int, default=50, help="Upper latency %% for integer-cap sweep.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = OptLoopProfile.load(args.profile)
    unit = profile.int_costs[profile.k_max]
    lo = args.min_pct * profile.steps
    hi = args.max_pct * profile.steps

    joint = solve_budget_frontier(
        profile.e_act,
        profile.e_cache,
        profile.int_costs,
        list(range(1, profile.k_max + 1)),
        hi,
        max_run=profile.max_run,
    )
    step_only = solve_budget_frontier(
        profile.e_act,
        profile.e_cache,
        profile.int_costs,
        [profile.k_max],
        hi,
        max_run=profile.max_run,
    )

    grid = np.arange(lo, hi + 1)
    diff = step_only[grid] - joint[grid]
    wins = diff > 1e-8
    whole_step_mask = (grid % unit) == 0

    print(f"Profile: {profile.backbone} (T={profile.steps}, K_max={profile.k_max}, costs={profile.int_costs})")
    print(f"Sweep [{lo}, {hi}] ({len(grid)} integer caps):")
    print(f"  Whole-step caps ({int(whole_step_mask.sum())}): {int(wins[whole_step_mask].sum())} mixed-depth wins")
    print(f"  All integer caps ({len(grid)}): {int(wins.sum())} mixed-depth wins (discrete slack)")

    sample_caps = [c for c in (600, 800, 1000, 1054, 1200, 1500, 1570, 2000, 2500, 5000) if c <= hi]
    examples = {}
    for cap in sample_caps:
        if np.isfinite(joint[cap]) and np.isfinite(step_only[cap]):
            gain_pct = 100.0 * (step_only[cap] - joint[cap]) / step_only[cap]
            examples[str(cap)] = {
                "joint": float(joint[cap]),
                "step_only": float(step_only[cap]),
                "surrogate_gain_pct": float(gain_pct),
            }
            print(f"  B={cap:4d}: joint={joint[cap]:9.2f} | step_only={step_only[cap]:9.2f} | gain={gain_pct:+.2f}%")

    # Synthetic c_fix phase check at 6%, 8%, 10%, 12%, 15%, 20%, 25%
    phase_caps = [int(round(p * profile.steps)) for p in (6, 8, 10, 12, 15, 20, 25) if int(round(p * profile.steps)) <= hi]
    phase_table: dict[str, dict[str, float]] = {}
    print("\nFixed-overhead phase scan (surrogate gain % of mixed vs step-only):")
    for label, costs in [("measured", profile.int_costs)] + [
        (f"c_fix={cf:.2f}", synthetic_costs(cf, profile.k_max, unit)) for cf in (0.0, 0.2, 0.4, 0.6)
    ]:
        f_j = solve_budget_frontier(
            profile.e_act, profile.e_cache, costs, list(range(1, profile.k_max + 1)), max(phase_caps), max_run=profile.max_run
        )
        f_s = solve_budget_frontier(
            profile.e_act, profile.e_cache, costs, [profile.k_max], max(phase_caps), max_run=profile.max_run
        )
        row = {}
        parts = []
        for cap in phase_caps:
            pct_label = f"{cap // profile.steps}%"
            gain = 100.0 * (f_s[cap] - f_j[cap]) / f_s[cap] if np.isfinite(f_s[cap]) and np.isfinite(f_j[cap]) else 0.0
            row[pct_label] = round(float(gain), 3)
            parts.append(f"{pct_label}={gain:+.2f}%")
        phase_table[label] = row
        print(f"  {label:10s} {costs}: " + ", ".join(parts))

    if args.out is not None:
        report = {
            "backbone": profile.backbone,
            "int_costs": profile.int_costs,
            "max_run": profile.max_run,
            "sweep_range": [lo, hi],
            "whole_step_caps_checked": int(whole_step_mask.sum()),
            "whole_step_mixed_wins": int(wins[whole_step_mask].sum()),
            "integer_caps_checked": int(len(grid)),
            "integer_cap_mixed_wins": int(wins.sum()),
            "examples": examples,
            "phase_scan_gain_pct": phase_table,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved regime analysis to {args.out}")


if __name__ == "__main__":
    main()
