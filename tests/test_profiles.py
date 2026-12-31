"""Verify archived profiles, pre-solved paper schedules, discrete-slack regimes, and CLIs."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from optloop import (
    OptLoopProfile,
    OptLoopSchedule,
    solve_budget_frontier,
    solve_joint_markov_dp,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "profiles"


class TestArchivedProfilesAndSchedules(unittest.TestCase):
    def test_all_pre_solved_schedules_reproduce_exactly(self) -> None:
        bundle = json.loads((PROFILES / "schedules.json").read_text(encoding="utf-8"))
        profile_map = {
            "looped_dit_b16": PROFILES / "looped_dit_b16_t100_r35.json",
            "surjo_image": PROFILES / "surjo_image_t50_r15.json",
            "sdxsv3": PROFILES / "sdxsv3_t28_r10.json",
        }
        for backbone, ppath in profile_map.items():
            prof = OptLoopProfile.load(ppath)
            for tag, entry in bundle[backbone].items():
                saved = OptLoopSchedule.from_dict(entry)
                res = solve_joint_markov_dp(
                    e_act=prof.e_act,
                    e_cache=prof.e_cache,
                    step_costs=prof.int_costs,
                    budget=saved.budget,
                    allowed_actions=list(range(0, prof.k_max + 1)),
                    max_run=prof.max_run,
                )
                self.assertEqual(res.schedule, saved.schedule, f"Schedule mismatch for {backbone}/{tag}")
                self.assertEqual(res.used_budget, saved.used_budget)
                self.assertAlmostEqual(res.objective, saved.objective, places=6)

    def test_looped_dit_regime_and_discrete_slack_audit(self) -> None:
        prof = OptLoopProfile.load(PROFILES / "looped_dit_b16_t100_r35.json")
        self.assertAlmostEqual(prof.c_fix, 0.394492, places=5)
        self.assertEqual(prof.int_costs, [0, 54, 70, 85, 100])

        joint = solve_budget_frontier(prof.e_act, prof.e_cache, prof.int_costs, [1, 2, 3, 4], 5000, max_run=35)
        full = solve_budget_frontier(prof.e_act, prof.e_cache, prof.int_costs, [4], 5000, max_run=35)

        grid = np.arange(1000, 5001)
        wins = (full[grid] - joint[grid]) > 1e-8
        # All 41 whole-step caps (10%..50%) agree with step-only DP
        self.assertEqual(int(wins[::100].sum()), 0)
        # 741 of 4,001 intermediate integer caps strictly benefit from shallow updates
        self.assertEqual(int(wins.sum()), 741)
        # Documented discrete-slack examples B=1054 and B=1570
        self.assertGreater(full[1054] - joint[1054], 90.0)
        self.assertGreater(full[1570] - joint[1570], 17.0)
        # 6% mixed-depth regime beats step-only surrogate by >3%
        self.assertGreater((full[600] - joint[600]) / full[600], 0.03)

    def test_cross_backbone_mixed_depth_activations(self) -> None:
        surjo = OptLoopProfile.load(PROFILES / "surjo_image_t50_r15.json")
        self.assertAlmostEqual(surjo.c_fix, 0.638278, places=5)
        res_surjo = solve_joint_markov_dp(
            surjo.e_act, surjo.e_cache, surjo.int_costs, surjo.budget_from_fraction(0.25), [0, 1, 2], max_run=15
        )
        self.assertEqual(res_surjo.action_counts, {0: 37, 1: 3, 2: 10})

        sdxs = OptLoopProfile.load(PROFILES / "sdxsv3_t28_r10.json")
        self.assertAlmostEqual(sdxs.c_fix, 0.174938, places=5)
        res_sdxs = solve_joint_markov_dp(
            sdxs.e_act, sdxs.e_cache, sdxs.int_costs, sdxs.budget_from_fraction(0.35), [0, 1, 2], max_run=10
        )
        self.assertEqual(res_sdxs.action_counts, {0: 18, 1: 1, 2: 9})

    def test_cli_scripts_run_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_sched = Path(tmpdir) / "sched.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/solve_schedule.py"),
                    "--profile",
                    str(PROFILES / "looped_dit_b16_t100_r35.json"),
                    "--latency-pct",
                    "15",
                    "--out",
                    str(out_sched),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("Active steps : 15 / 100", proc.stdout)
            loaded = OptLoopSchedule.load(out_sched)
            self.assertEqual(loaded.active_steps, 15)

            out_regime = Path(tmpdir) / "regime.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/analyze_regimes.py"),
                    "--profile",
                    str(PROFILES / "looped_dit_b16_t100_r35.json"),
                    "--out",
                    str(out_regime),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            rep = json.loads(out_regime.read_text(encoding="utf-8"))
            self.assertEqual(rep["whole_step_mixed_wins"], 0)
            self.assertEqual(rep["integer_cap_mixed_wins"], 741)


if __name__ == "__main__":
    unittest.main()
