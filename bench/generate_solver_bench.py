"""Generate and verify the frozen 30-problem solver benchmark (N = 6..150).

Every problem's global optimum is proven exactly via SciPy HiGHS MILP
(McCormick linearization of binary quadratic terms) and cross-checked against
exhaustive brute force for all N <= 14.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server import build_qubo, evaluate_state  # noqa: E402


def solve_exact_milp(
    num_vars: int,
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]],
    hard_constraints: list[dict[str, Any]],
    time_limit: float = 60.0,
) -> tuple[float, list[int], float]:
    """Solve binary quadratic maximization exactly using HiGHS MILP."""
    pair_weights: dict[tuple[int, int], float] = {}
    for a, b, w in quadratic_interactions:
        if w == 0.0:
            continue
        i, j = (a, b) if a < b else (b, a)
        pair_weights[(i, j)] = pair_weights.get((i, j), 0.0) + float(w)

    pairs = [(i, j, w) for (i, j), w in sorted(pair_weights.items()) if abs(w) > 1e-12]
    m = len(pairs)
    total_vars = num_vars + m

    c = np.zeros(total_vars, dtype=np.float64)
    for i, w in enumerate(linear_weights):
        c[i] = -float(w)
    for k, (_, _, w) in enumerate(pairs):
        c[num_vars + k] = -float(w)

    integrality = np.zeros(total_vars, dtype=np.int8)
    integrality[:num_vars] = 1
    bounds = Bounds(np.zeros(total_vars), np.ones(total_vars))

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    r = 0

    for k, (i, j, w) in enumerate(pairs):
        yk = num_vars + k
        if w > 0.0:
            # y_k <= x_i and y_k <= x_j
            rows.extend([r, r])
            cols.extend([yk, i])
            data.extend([1.0, -1.0])
            lb.append(-np.inf)
            ub.append(0.0)
            r += 1

            rows.extend([r, r])
            cols.extend([yk, j])
            data.extend([1.0, -1.0])
            lb.append(-np.inf)
            ub.append(0.0)
            r += 1
        else:
            # x_i + x_j - y_k <= 1
            rows.extend([r, r, r])
            cols.extend([i, j, yk])
            data.extend([1.0, 1.0, -1.0])
            lb.append(-np.inf)
            ub.append(1.0)
            r += 1

    for rule in hard_constraints:
        c_type = rule["type"]
        if c_type == "mutex":
            for idx in rule["indices"]:
                rows.append(r)
                cols.append(idx)
                data.append(1.0)
            lb.append(-np.inf)
            ub.append(1.0)
            r += 1
        elif c_type == "exact_k":
            for idx in rule["indices"]:
                rows.append(r)
                cols.append(idx)
                data.append(1.0)
            lb.append(float(rule["k"]))
            ub.append(float(rule["k"]))
            r += 1
        elif c_type == "requires":
            a = rule["if_index"]
            b = rule["then_index"]
            rows.extend([r, r])
            cols.extend([a, b])
            data.extend([1.0, -1.0])
            lb.append(-np.inf)
            ub.append(0.0)
            r += 1

    constraints = None
    if r > 0:
        mat = sparse.csc_matrix((data, (rows, cols)), shape=(r, total_vars))
        constraints = LinearConstraint(mat, lb, ub)

    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"mip_rel_gap": 0.0, "time_limit": time_limit},
    )
    dt = time.perf_counter() - t0
    if not res.success or res.status != 0 or res.x is None:
        raise RuntimeError(f"MILP failed to prove optimality: status={res.status}, msg={res.message}")

    bits = [int(round(res.x[i])) for i in range(num_vars)]
    obj = sum(linear_weights[i] * bits[i] for i in range(num_vars))
    for i, j, w in pairs:
        obj += w * bits[i] * bits[j]
    return round(float(obj), 6), bits, dt


def solve_exact_brute_force(
    num_vars: int,
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]],
    hard_constraints: list[dict[str, Any]],
) -> float:
    """Vectorized exhaustive brute force verification for N <= 14."""
    assert num_vars <= 14
    dim = 1 << num_vars
    basis = np.arange(dim, dtype=np.int64)
    x = np.vstack([(basis >> i) & 1 for i in range(num_vars)]).astype(np.float64)

    scores = np.asarray(linear_weights, dtype=np.float64) @ x
    for a, b, w in quadratic_interactions:
        scores += float(w) * (x[a] * x[b])

    feasible = np.ones(dim, dtype=bool)
    for rule in hard_constraints:
        c_type = rule["type"]
        if c_type == "mutex":
            feasible &= x[rule["indices"]].sum(axis=0) <= 1.0 + 1e-9
        elif c_type == "exact_k":
            feasible &= np.abs(x[rule["indices"]].sum(axis=0) - rule["k"]) <= 1e-9
        elif c_type == "requires":
            a = rule["if_index"]
            b = rule["then_index"]
            feasible &= ~((x[a] > 0.5) & (x[b] < 0.5))

    if not np.any(feasible):
        raise RuntimeError("Problem has no feasible assignment.")
    return round(float(np.max(scores[feasible])), 6)


def make_architecture_problem(pid: str, n: int, seed: int) -> dict[str, Any]:
    """Modular multi-tier system architecture with mutex, exact_k, and requires."""
    rng = np.random.default_rng(seed)
    variables = [f"svc_{i}" for i in range(n)]
    linear = [round(float(x), 2) for x in rng.uniform(-1.5, 4.5, n)]
    quad: list[tuple[int, int, float]] = []
    constraints: list[dict[str, Any]] = []

    # Partition variables into blocks of 5 or smaller for clean tier structure
    pos = 0
    block_idx = 0
    prev_anchor = None
    while pos < n:
        rem = n - pos
        size = min(5, rem)
        idxs = list(range(pos, pos + size))
        if size >= 3 and block_idx % 2 == 0:
            constraints.append({"type": "exact_k", "indices": idxs[:3], "k": 1})
            if size >= 5:
                constraints.append({"type": "requires", "if_index": idxs[4], "then_index": idxs[3]})
        elif size >= 2:
            constraints.append({"type": "mutex", "indices": idxs[:2]})
            if size >= 4:
                constraints.append({"type": "requires", "if_index": idxs[3], "then_index": idxs[2]})

        # Intra-block synergies/conflicts
        for a_pos in range(size):
            for b_pos in range(a_pos + 1, size):
                if rng.random() < 0.45:
                    w = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 3.5)), 2)
                    quad.append((idxs[a_pos], idxs[b_pos], w))

        # Sparse cross-block couplings (keeps structure modular & MILP fast)
        if prev_anchor is not None:
            w = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 3.0)), 2)
            quad.append((prev_anchor, idxs[0], w))
            if size >= 3 and rng.random() < 0.6:
                w2 = round(float(rng.uniform(0.5, 2.5)), 2)
                quad.append((prev_anchor, idxs[2], w2))
        prev_anchor = idxs[min(size - 1, 2)]
        pos += size
        block_idx += 1

    return {
        "id": pid,
        "domain": "architecture",
        "num_variables": n,
        "variables": variables,
        "linear_weights": linear,
        "quadratic_interactions": [[a, b, w] for a, b, w in quad],
        "hard_constraints": constraints,
    }


def make_strategy_problem(pid: str, n: int, seed: int) -> dict[str, Any]:
    """Multi-group GTM/product portfolio with exact_k budgets and channel conflicts."""
    rng = np.random.default_rng(seed)
    variables = [f"initiative_{i}" for i in range(n)]
    linear = [round(float(x), 2) for x in rng.uniform(0.5, 4.5, n)]
    quad: list[tuple[int, int, float]] = []
    constraints: list[dict[str, Any]] = []

    if n <= 14:
        k_val = max(2, n // 3)
        constraints.append({"type": "exact_k", "indices": list(range(n)), "k": k_val})
        for i in range(n):
            for j in range(i + 1, n):
                if (j - i) <= 3 and rng.random() < 0.55:
                    w = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 3.5)), 2)
                    quad.append((i, j, w))
    else:
        pos = 0
        while pos < n:
            size = min(10, n - pos)
            idxs = list(range(pos, pos + size))
            if size >= 4:
                constraints.append({"type": "exact_k", "indices": idxs, "k": max(1, size // 3)})
            for i in range(size):
                for j in range(i + 1, min(size, i + 4)):
                    if rng.random() < 0.5:
                        w = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 3.5)), 2)
                        quad.append((idxs[i], idxs[j], w))
            if pos >= 10:
                w = round(float(rng.uniform(0.5, 3.0)), 2)
                quad.append((pos - 2, pos + 1, w))
                if pos + 3 < n:
                    w2 = round(float(rng.uniform(-2.5, -0.5)), 2)
                    quad.append((pos - 5, pos + 3, w2))
            pos += size

    return {
        "id": pid,
        "domain": "strategy",
        "num_variables": n,
        "variables": variables,
        "linear_weights": linear,
        "quadratic_interactions": [[a, b, w] for a, b, w in quad],
        "hard_constraints": constraints,
    }


def make_debug_problem(pid: str, n: int, seed: int) -> dict[str, Any]:
    """Coupled fault-isolation / incident-triage graph with mutex & requires."""
    rng = np.random.default_rng(seed)
    variables = [f"suspect_{i}" for i in range(n)]
    linear = [round(float(x), 2) for x in rng.uniform(-2.0, 4.0, n)]
    quad: list[tuple[int, int, float]] = []
    constraints: list[dict[str, Any]] = []

    pos = 0
    while pos < n:
        size = min(6, n - pos)
        idxs = list(range(pos, pos + size))
        if size >= 3:
            constraints.append({"type": "mutex", "indices": idxs[:2]})
            constraints.append({"type": "requires", "if_index": idxs[2], "then_index": idxs[0]})
        if size >= 5:
            constraints.append({"type": "requires", "if_index": idxs[4], "then_index": idxs[3]})
        for i in range(size):
            for j in range(i + 1, size):
                if rng.random() < 0.45:
                    w = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 3.5)), 2)
                    quad.append((idxs[i], idxs[j], w))
        if pos >= 6:
            quad.append((pos - 1, pos, round(float(rng.uniform(-2.5, 2.5)), 2)))
            quad.append((pos - 3, pos + min(1, size - 1), round(float(rng.uniform(0.5, 3.0)), 2)))
        pos += size

    return {
        "id": pid,
        "domain": "debugging",
        "num_variables": n,
        "variables": variables,
        "linear_weights": linear,
        "quadratic_interactions": [[a, b, w] for a, b, w in quad],
        "hard_constraints": constraints,
    }


def make_maxcut_problem(pid: str, n: int, seed: int) -> dict[str, Any]:
    """Sparse ring + local chord weighted Max-Cut with v0 pinned to 1."""
    rng = np.random.default_rng(seed)
    variables = [f"n{i}" for i in range(n)]
    edges: dict[tuple[int, int], float] = {}

    for i in range(n):
        j = (i + 1) % n
        a, b = (i, j) if i < j else (j, i)
        edges[(a, b)] = round(float(rng.uniform(0.5, 2.0)), 2)
    # Add ring-2 chords sparsely so weights stay well within [-10, 10]
    for i in range(0, n, 2):
        j = (i + 2) % n
        a, b = (i, j) if i < j else (j, i)
        if (a, b) not in edges and a != b:
            edges[(a, b)] = round(float(rng.uniform(0.5, 1.8)), 2)
    # Add a few longer deterministic ladder chords for non-trivial global coupling
    stride = max(3, n // 4)
    for i in range(0, n // 2, max(1, n // 10)):
        j = (i + stride) % n
        a, b = (i, j) if i < j else (j, i)
        if (a, b) not in edges and a != b:
            edges[(a, b)] = round(float(rng.uniform(0.5, 1.5)), 2)

    linear = [0.0] * n
    quad: list[tuple[int, int, float]] = []
    for (u, v), w in sorted(edges.items()):
        linear[u] += w
        linear[v] += w
        quad.append((u, v, round(-2.0 * w, 4)))

    # Guard server [-10, 10] bounds by uniform scaling if any node degree is high
    max_abs = max(max(abs(x) for x in linear), max(abs(w) for _, _, w in quad), 1.0)
    if max_abs > 9.5:
        scale = 9.0 / max_abs
        linear = [round(x * scale, 4) for x in linear]
        quad = [(a, b, round(w * scale, 4)) for a, b, w in quad]
    else:
        linear = [round(x, 4) for x in linear]

    return {
        "id": pid,
        "domain": "logic",
        "num_variables": n,
        "variables": variables,
        "linear_weights": linear,
        "quadratic_interactions": [[a, b, w] for a, b, w in quad],
        "hard_constraints": [{"type": "exact_k", "indices": [0], "k": 1}],
    }


def make_logic_sat_problem(pid: str) -> dict[str, Any]:
    """6-variable coupled Boolean conflict/clause puzzle with unique exact optimum."""
    variables = [f"b{i}" for i in range(6)]
    linear = [2.0, 2.5, 1.5, 2.0, 2.5, 1.5]
    quad = [
        [0, 1, -3.5],
        [1, 2, 3.0],
        [2, 3, -3.0],
        [3, 4, 3.5],
        [4, 5, -3.0],
        [0, 5, 2.5],
        [1, 4, -2.5],
    ]
    constraints = [
        {"type": "mutex", "indices": [0, 3]},
        {"type": "requires", "if_index": 2, "then_index": 1},
    ]
    return {
        "id": pid,
        "domain": "logic",
        "num_variables": 6,
        "variables": variables,
        "linear_weights": linear,
        "quadratic_interactions": quad,
        "hard_constraints": constraints,
    }


def main() -> None:
    specs: list[dict[str, Any]] = [
        # Small (N = 6..14, 12 problems including four N=14 problems)
        make_architecture_problem("arch_06", 6, 101),
        make_logic_sat_problem("logic_06"),
        make_strategy_problem("strategy_08", 8, 103),
        make_maxcut_problem("maxcut_08", 8, 104),
        make_architecture_problem("arch_10", 10, 105),
        make_debug_problem("debug_10", 10, 106),
        make_strategy_problem("strategy_12", 12, 107),
        make_maxcut_problem("maxcut_12", 12, 108),
        make_architecture_problem("arch_14", 14, 109),
        make_maxcut_problem("maxcut_14", 14, 110),
        make_strategy_problem("strategy_14", 14, 111),
        make_debug_problem("debug_14", 14, 112),
        # Medium (N = 20..60, 9 problems)
        make_architecture_problem("arch_20", 20, 201),
        make_maxcut_problem("maxcut_20", 20, 202),
        make_strategy_problem("strategy_30", 30, 203),
        make_architecture_problem("arch_30", 30, 204),
        make_maxcut_problem("maxcut_40", 40, 205),
        make_debug_problem("debug_40", 40, 206),
        make_architecture_problem("arch_50", 50, 207),
        make_strategy_problem("strategy_50", 50, 208),
        make_architecture_problem("arch_60", 60, 209),
        # Large (N = 80..150, 9 problems including two N=140 and one N=150)
        make_maxcut_problem("maxcut_80", 80, 301),
        make_architecture_problem("arch_80", 80, 302),
        make_strategy_problem("strategy_100", 100, 303),
        make_debug_problem("debug_100", 100, 304),
        make_architecture_problem("arch_120", 120, 305),
        make_maxcut_problem("maxcut_120", 120, 306),
        make_architecture_problem("arch_140", 140, 307),
        make_maxcut_problem("maxcut_140", 140, 308),
        make_strategy_problem("strategy_150", 150, 309),
    ]
    assert len(specs) == 30

    verified_problems: list[dict[str, Any]] = []
    for prob in specs:
        n = prob["num_variables"]
        lin = prob["linear_weights"]
        quad = [tuple(item) for item in prob["quadratic_interactions"]]
        cons = prob["hard_constraints"]

        # Sanity check all weights in [-10, 10]
        assert all(-10.0 <= w <= 10.0 for w in lin), f"Linear bound fail in {prob['id']}"
        assert all(-10.0 <= w <= 10.0 for _, _, w in quad), f"Quad bound fail in {prob['id']}"

        opt_score, opt_bits, milp_s = solve_exact_milp(n, lin, quad, cons, time_limit=60.0)
        method = "milp_exact"
        if n <= 14:
            bf_score = solve_exact_brute_force(n, lin, quad, cons)
            assert abs(bf_score - opt_score) <= 1e-5, (
                f"Mismatch on {prob['id']}: milp={opt_score}, bf={bf_score}"
            )
            method = "brute_force+milp"

        # Double-check optimum via server's own evaluate_state
        q_obj, q_tot, pen_off = build_qubo(lin, quad, cons)
        ev = evaluate_state(opt_bits, prob["variables"], q_obj, q_tot, pen_off, cons)
        assert ev["constraints_satisfied"] is True, f"Infeasible MILP solution on {prob['id']}"
        assert abs(ev["objective_score"] - opt_score) <= 1e-5

        prob["verified_optimal_score"] = opt_score
        prob["verified_method"] = method
        prob["milp_verify_seconds"] = round(milp_s, 4)
        prob["example_optimal_bitstring"] = "".join(str(b) for b in opt_bits)
        verified_problems.append(prob)
        print(
            f"Verified {prob['id']:14s} N={n:3d} edges={len(quad):3d} "
            f"cons={len(cons):2d} opt={opt_score:8.3f} ({method}, {milp_s:.3f}s)"
        )

    out_path = ROOT / "bench" / "solver_problems.json"
    out_path.write_text(json.dumps(verified_problems, indent=2) + "\n")
    print(f"\nWrote {len(verified_problems)} verified problems to {out_path}")


if __name__ == "__main__":
    main()
