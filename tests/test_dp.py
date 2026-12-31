"""Unit tests for OptLoop's exact Markov DP solver, latency model, and frontier sweep."""

from __future__ import annotations

import itertools
import unittest

import numpy as np

from optloop import (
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


def _brute_force_dp(
    e_act: np.ndarray,
    e_cache: np.ndarray,
    step_costs: list[int],
    budget: int,
    allowed_actions: list[int],
    step_weights: np.ndarray,
    max_run: int,
) -> tuple[float, list[int]]:
    steps = e_act.shape[0]
    best_val = float("inf")
    best_sched: list[int] = []
    for seq in itertools.product(allowed_actions, repeat=steps):
        if seq[0] == 0:
            continue
        cost = sum(step_costs[a] for a in seq)
        if cost > budget:
            continue
        val = 0.0
        run = 0
        k_last = seq[0]
        feasible = True
        for i, a in enumerate(seq):
            if a == 0:
                run += 1
                if run > max_run:
                    feasible = False
                    break
                val += float(step_weights[i] * e_cache[i, run - 1, k_last - 1])
            else:
                run = 0
                k_last = a
                val += float(step_weights[i] * e_act[i, a - 1])
        if feasible and val < best_val:
            best_val = val
            best_sched = list(seq)
    return best_val, best_sched


class TestMarkovDP(unittest.TestCase):
    def test_exactness_against_brute_force_zero_skip_cost(self) -> None:
        rng = np.random.default_rng(42)
        T, K, R = 6, 3, 3
        e_act = rng.uniform(0.1, 10.0, size=(T, K))
        e_act[:, -1] = 0.0
        e_cache = rng.uniform(0.1, 15.0, size=(T, R, K))
        costs = [0, 5, 8, 10]
        weights = lipschitz_weights(T, 0.8)

        for budget in (15, 23, 30, 42, 60):
            res = solve_joint_markov_dp(
                e_act, e_cache, costs, budget, [0, 1, 2, 3], step_weights=weights, max_run=R
            )
            bf_val, _ = _brute_force_dp(e_act, e_cache, costs, budget, [0, 1, 2, 3], weights, R)
            self.assertAlmostEqual(res.objective, bf_val, places=8)
            self.assertEqual(res.used_budget, sum(costs[a] for a in res.schedule))
            self.assertLessEqual(res.used_budget, budget)
            self.assertGreater(res.schedule[0], 0)

    def test_exactness_against_brute_force_nonzero_skip_cost(self) -> None:
        rng = np.random.default_rng(7)
        T, K, R = 5, 2, 2
        e_act = rng.uniform(0.2, 8.0, size=(T, K))
        e_act[:, -1] = 0.0
        e_cache = rng.uniform(0.2, 12.0, size=(T, R, K))
        costs = [1, 4, 7]
        weights = prediction_weights(T)

        for budget in (12, 18, 25, 35):
            res = solve_joint_markov_dp(
                e_act, e_cache, costs, budget, [0, 1, 2], step_weights=weights, max_run=R
            )
            bf_val, _ = _brute_force_dp(e_act, e_cache, costs, budget, [0, 1, 2], weights, R)
            self.assertAlmostEqual(res.objective, bf_val, places=8)
            self.assertEqual(res.used_budget, sum(costs[a] for a in res.schedule))

    def test_special_cases_step_only_and_loop_only(self) -> None:
        rng = np.random.default_rng(123)
        T, K, R = 6, 3, 2
        e_act = rng.uniform(0.1, 10.0, size=(T, K))
        e_act[:, -1] = 0.0
        e_cache = rng.uniform(0.1, 10.0, size=(T, R, K))
        costs = [0, 4, 7, 10]
        w = uniform_weights(T)

        step_res = solve_step_only_dp(e_act, e_cache, costs, budget=30, max_run=R)
        bf_step, _ = _brute_force_dp(e_act, e_cache, costs, 30, [0, 3], w, R)
        self.assertAlmostEqual(step_res.objective, bf_step, places=8)
        self.assertTrue(set(step_res.schedule).issubset({0, 3}))

        loop_res = solve_loop_only_dp(e_act, costs, budget=40)
        bf_loop, _ = _brute_force_dp(e_act, e_cache, costs, 40, [1, 2, 3], w, 0)
        self.assertAlmostEqual(loop_res.objective, bf_loop, places=8)
        self.assertNotIn(0, loop_res.schedule)

    def test_frontier_matches_individual_dp_solves(self) -> None:
        rng = np.random.default_rng(99)
        T, K, R = 8, 3, 3
        e_act = rng.uniform(0.5, 9.0, size=(T, K))
        e_act[:, -1] = 0.0
        e_cache = rng.uniform(0.5, 12.0, size=(T, R, K))
        costs = [0, 5, 8, 10]
        max_b = 50
        frontier = solve_budget_frontier(e_act, e_cache, costs, [1, 2, 3], max_b, max_run=R)

        req = min_feasible_budget(T, costs, [0, 1, 2, 3], R)
        self.assertTrue(np.all(np.isinf(frontier[:req])))
        for b in range(req, max_b + 1, 5):
            res = solve_joint_markov_dp(e_act, e_cache, costs, b, [0, 1, 2, 3], max_run=R)
            self.assertAlmostEqual(frontier[b], res.objective, places=8)

    def test_infeasible_budget_raises_value_error(self) -> None:
        e_act = np.ones((10, 2))
        e_act[:, -1] = 0.0
        e_cache = np.ones((10, 2, 2))
        costs = [0, 50, 100]
        # Need ceil(10 / 3) = 4 active steps -> min budget 200
        self.assertEqual(min_feasible_budget(10, costs, [0, 1, 2], max_run=2), 200)
        with self.assertRaises(ValueError):
            solve_joint_markov_dp(e_act, e_cache, costs, budget=199, allowed_actions=[0, 1, 2], max_run=2)

    def test_fixed_overhead_fit_and_quantization(self) -> None:
        step_ms = {0: 0.0, 1: 27.125622367, 2: 34.799501447, 3: 42.385561334, 4: 49.826161001}
        self.assertAlmostEqual(fit_fixed_overhead(step_ms), 0.394492, places=5)
        self.assertEqual(quantize_latencies(step_ms), [0, 54, 70, 85, 100])


if __name__ == "__main__":
    unittest.main()
