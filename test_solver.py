"""Verification suite for quantum-state-optimizer (QAOA + QUBO/Ising + FastMCP)."""

from __future__ import annotations

import itertools
import json
from typing import Any

import numpy as np
import pytest

from server import (
    MAX_QUBITS,
    PENALTY_WEIGHT,
    build_qubo,
    evaluate_state,
    mcp,
    optimize_decision_space,
    qubo_to_ising,
)


def brute_force_optimum(
    variables: list[str],
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]],
    hard_constraints: list[dict[str, Any]],
) -> tuple[float, set[str]]:
    """Exhaustively compute the exact feasible classical global optimum.

    Returns:
        Tuple of ``(best_objective_score, set_of_optimal_variable_order_bitstrings)``.
    """
    q_obj, q_total, penalty_offset = build_qubo(
        linear_weights=linear_weights,
        quadratic_interactions=quadratic_interactions,
        hard_constraints=hard_constraints,
        penalty_weight=PENALTY_WEIGHT,
    )
    best_score = float("-inf")
    best_bitstrings: set[str] = set()

    for bits_tuple in itertools.product((0, 1), repeat=len(variables)):
        bits = list(bits_tuple)
        res = evaluate_state(
            bits=bits,
            variables=variables,
            q_obj=q_obj,
            q_total=q_total,
            penalty_offset=penalty_offset,
            hard_constraints=hard_constraints,
        )
        if not res["constraints_satisfied"]:
            continue
        score = res["objective_score"]
        bitstr = "".join(str(b) for b in bits)
        if score > best_score + 1e-9:
            best_score = score
            best_bitstrings = {bitstr}
        elif abs(score - best_score) <= 1e-9:
            best_bitstrings.add(bitstr)

    assert best_bitstrings, "Test instance has no feasible classical solution."
    return best_score, best_bitstrings


def test_architecture_tradeoff_mutex_and_requires() -> None:
    """Architecture trade-off: compute/storage/caching layers with mutex & requires."""
    variables = [
        "serverless_compute",  # 0
        "k8s_cluster",         # 1 (mutually exclusive with 0)
        "postgres_rds",        # 2
        "redis_cache",         # 3 (requires postgres_rds)
        "edge_cdn",            # 4
    ]
    linear_weights = [
        3.5,  # serverless_compute: strong baseline, low ops cost
        2.0,  # k8s_cluster: higher ops overhead
        4.0,  # postgres_rds: core relational store
        2.5,  # redis_cache: fast read path
        1.5,  # edge_cdn: static/edge speedup
    ]
    quadratic_interactions = [
        (0, 2, 2.0),   # serverless + postgres synergy
        (2, 3, 3.0),   # postgres + redis strong synergy
        (1, 3, 1.0),   # k8s + redis mild synergy
        (0, 4, 2.0),   # serverless + cdn synergy
        (1, 4, -1.5),  # k8s + cdn slight conflict/duplication
    ]
    hard_constraints = [
        {"type": "mutex", "indices": [0, 1]},
        {"type": "requires", "if_index": 3, "then_index": 2},
    ]

    expected_score, expected_optima = brute_force_optimum(
        variables, linear_weights, quadratic_interactions, hard_constraints
    )
    result = optimize_decision_space(
        variables=variables,
        linear_weights=linear_weights,
        quadratic_interactions=quadratic_interactions,
        hard_constraints=hard_constraints,
        seed=42,
        solver="qaoa",
    )

    assert result["status"] == "ok", f"Unexpected error: {result}"
    assert result["shots"] == 4096
    assert result["qaoa"]["reps"] == 3
    assert result["qaoa"]["optimizer"] == "COBYLA"
    assert result["qaoa"]["maxiter"] == 120
    assert len(result["top_states"]) == 3

    top = result["top_states"][0]
    assert top["constraints_satisfied"] is True
    assert top["penalty_cost"] == pytest.approx(0.0, abs=1e-6)
    assert top["bitstring"] in expected_optima
    assert top["objective_score"] == pytest.approx(expected_score, abs=1e-6)
    assert top["assignment"]["serverless_compute"] == "SELECTED (1)"
    assert top["assignment"]["k8s_cluster"] == "EXCLUDED (0)"
    assert top["assignment"]["postgres_rds"] == "SELECTED (1)"
    assert top["assignment"]["redis_cache"] == "SELECTED (1)"
    assert top["assignment"]["edge_cdn"] == "SELECTED (1)"


def test_product_strategy_exact_k_synergy() -> None:
    """Product strategy: maximize growth synergy subject to an exact_k=2 resource cap."""
    variables = [
        "seo_content",      # 0
        "paid_search",      # 1
        "product_led_free", # 2
        "enterprise_sales", # 3
        "community_events", # 4
    ]
    linear_weights = [
        2.5,  # seo_content
        2.0,  # paid_search
        3.0,  # product_led_free
        2.8,  # enterprise_sales
        1.8,  # community_events
    ]
    quadratic_interactions = [
        (0, 2, 4.5),   # SEO + PLG free tier flywheel
        (1, 2, -2.0),  # Paid + PLG cannibalization
        (3, 4, 2.5),   # Enterprise + community synergy
        (0, 4, 1.5),   # SEO + community synergy
        (1, 3, -1.0),  # Paid + enterprise mismatch
    ]
    hard_constraints = [
        {"type": "exact_k", "indices": [0, 1, 2, 3, 4], "k": 2},
    ]

    expected_score, expected_optima = brute_force_optimum(
        variables, linear_weights, quadratic_interactions, hard_constraints
    )
    result = optimize_decision_space(
        variables=variables,
        linear_weights=linear_weights,
        quadratic_interactions=quadratic_interactions,
        hard_constraints=hard_constraints,
        seed=42,
    )

    assert result["status"] == "ok", f"Unexpected error: {result}"
    top = result["top_states"][0]
    assert top["constraints_satisfied"] is True
    assert top["penalty_cost"] == pytest.approx(0.0, abs=1e-6)
    assert len(top["selected"]) == 2
    assert top["bitstring"] in expected_optima
    assert top["objective_score"] == pytest.approx(expected_score, abs=1e-6)
    assert set(top["selected"]) == {"seo_content", "product_led_free"}


def test_math_logic_puzzle_max_cut_4_var() -> None:
    """NP-hard logic puzzle: 4-vertex weighted Max-Cut matched to brute-force optimum.

    For each undirected edge (u, v) with positive weight w_uv, the cut indicator
    is x_u + x_v - 2 x_u x_v. Summing across all edges gives:
        linear_weights[u] = sum_{v ~ u} w_uv
        quadratic_interactions = [(u, v, -2 * w_uv)]
    Pin x_0 = 1 (symmetry breaking via exact_k on [0]) to make the optimal cut unique.
    """
    variables = ["v0", "v1", "v2", "v3"]
    # Diamond graph with heavy edges across the optimal partition {0, 2} vs {1, 3}
    edges = [
        (0, 1, 2.0),
        (0, 3, 2.0),
        (1, 2, 2.0),
        (2, 3, 2.0),
        (1, 3, 1.0),
    ]
    linear_weights = [0.0] * len(variables)
    quadratic_interactions: list[tuple[int, int, float]] = []
    for u, v, w in edges:
        linear_weights[u] += w
        linear_weights[v] += w
        quadratic_interactions.append((u, v, -2.0 * w))

    hard_constraints = [
        {"type": "exact_k", "indices": [0], "k": 1},
    ]

    expected_score, expected_optima = brute_force_optimum(
        variables, linear_weights, quadratic_interactions, hard_constraints
    )
    assert expected_score == pytest.approx(8.0)
    assert expected_optima == {"1010"}

    result = optimize_decision_space(
        variables=variables,
        linear_weights=linear_weights,
        quadratic_interactions=quadratic_interactions,
        hard_constraints=hard_constraints,
        seed=42,
        solver="qaoa",
    )

    assert result["status"] == "ok", f"Unexpected error: {result}"
    top = result["top_states"][0]
    assert top["constraints_satisfied"] is True
    assert top["bitstring"] == "1010"
    assert top["objective_score"] == pytest.approx(8.0, abs=1e-6)
    assert top["probability"] > result["top_states"][1]["probability"]


def test_qubo_to_ising_exact_spectral_equivalence() -> None:
    """Every computational basis state eigenvalue matches QUBO energy to 1e-9."""
    linear_weights = [1.5, -2.0, 3.2, -0.7]
    quadratic_interactions = [(0, 1, 2.5), (1, 2, -1.8), (2, 3, 0.9), (0, 3, -0.4)]
    hard_constraints = [
        {"type": "mutex", "indices": [0, 1, 2]},
        {"type": "requires", "if_index": 3, "then_index": 2},
    ]

    q_obj, q_total, penalty_offset = build_qubo(
        linear_weights, quadratic_interactions, hard_constraints, PENALTY_WEIGHT
    )
    hamiltonian, _, _, ising_offset, is_trivial = qubo_to_ising(q_total, penalty_offset)
    assert is_trivial is False

    matrix_diag = np.real(np.diag(hamiltonian.to_matrix()))
    n = len(linear_weights)
    for basis_idx in range(1 << n):
        # Qiskit computational basis index uses little-endian bit order.
        bits = [(basis_idx >> i) & 1 for i in range(n)]
        x = np.asarray(bits, dtype=np.float64)
        qubo_energy = float(x @ q_total @ x + penalty_offset)
        ising_energy = float(matrix_diag[basis_idx] + ising_offset)
        assert ising_energy == pytest.approx(qubo_energy, abs=1e-9)

        # Objective + penalty decomposition check
        obj_score = float(-(x @ q_obj @ x))
        assert qubo_energy >= -obj_score - 1e-9


def test_determinism_same_seed() -> None:
    """Repeated calls with identical seed produce bit-for-bit identical results."""
    kwargs: dict[str, Any] = {
        "variables": ["a", "b", "c"],
        "linear_weights": [1.0, 2.0, 3.0],
        "quadratic_interactions": [(0, 1, 1.5), (1, 2, -1.0)],
        "hard_constraints": [{"type": "mutex", "indices": [0, 2]}],
        "seed": 123,
    }
    first = optimize_decision_space(**kwargs)
    second = optimize_decision_space(**kwargs)
    assert first["status"] == "ok", f"Unexpected error: {first}"
    assert first == second


def test_trivial_zero_hamiltonian() -> None:
    """All-zero weights with no constraints returns cleanly without QAOA failure."""
    result = optimize_decision_space(
        variables=["a", "b"],
        linear_weights=[0.0, 0.0],
        quadratic_interactions=[],
        hard_constraints=[],
        seed=7,
        solver="qaoa",
    )
    assert result["status"] == "ok"
    assert result["qaoa"]["hamiltonian_terms"] == 0
    assert len(result["top_states"]) == 3


@pytest.mark.parametrize(
    ("kwargs", "expected_field"),
    [
        (
            {
                "variables": [f"x{i}" for i in range(MAX_QUBITS + 1)],
                "linear_weights": [1.0] * (MAX_QUBITS + 1),
            },
            "variables",
        ),
        (
            {
                "variables": ["a", "b"],
                "linear_weights": [1.0],
            },
            "linear_weights",
        ),
        (
            {
                "variables": ["a", "b"],
                "linear_weights": [11.0, 0.0],
            },
            "linear_weights[0]",
        ),
        (
            {
                "variables": ["a", "b"],
                "linear_weights": [1.0, 1.0],
                "quadratic_interactions": [(0, 2, 1.0)],
            },
            "quadratic_interactions[0][1]",
        ),
        (
            {
                "variables": ["a", "b"],
                "linear_weights": [1.0, 1.0],
                "quadratic_interactions": [(1, 1, 2.0)],
            },
            "quadratic_interactions[0]",
        ),
        (
            {
                "variables": ["a", "b"],
                "linear_weights": [1.0, 1.0],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1], "k": 3}],
            },
            "hard_constraints[0].k",
        ),
        (
            {
                "variables": ["a", "b"],
                "linear_weights": [1.0, 1.0],
                "hard_constraints": [{"type": "unknown", "indices": [0, 1]}],
            },
            "hard_constraints[0].type",
        ),
        (
            {
                "variables": ["a", "a"],
                "linear_weights": [1.0, 1.0],
            },
            "variables[1]",
        ),
        (
            {
                "variables": ["a", "b"],
                "linear_weights": [True, 1.0],
            },
            "linear_weights[0]",
        ),
    ],
)
def test_validation_returns_structured_json_errors(
    kwargs: dict[str, Any], expected_field: str
) -> None:
    """Malformed inputs return structured JSON-serializable error payloads."""
    result = optimize_decision_space(**kwargs)
    assert result["status"] == "error"
    assert result["error_type"] == "validation_error"
    assert result["field"] == expected_field
    # Must round-trip cleanly as JSON for MCP clients.
    assert json.loads(json.dumps(result))["status"] == "error"


def test_vectorized_qaoa_matches_qiskit_ansatz() -> None:
    """Vectorized NumPy QAOA statevector matches Qiskit qaoa_ansatz to 1e-12."""
    from qiskit.circuit.library import qaoa_ansatz
    from qiskit.quantum_info import Statevector
    from server import _evolve_qaoa_statevector, _ising_diagonal, _partition_qaoa_parameters

    lin = [1.5, -2.0, 3.0, -0.5]
    quad = [(0, 1, 2.0), (1, 2, -1.5), (2, 3, 1.0)]
    cons = [{"type": "mutex", "indices": [0, 2]}]
    _, q_tot, pen_off = build_qubo(lin, quad, cons, PENALTY_WEIGHT)
    ham, h, j, _, _ = qubo_to_ising(q_tot, pen_off)
    gammas = np.array([0.02, 0.04, 0.07], dtype=np.float64)
    betas = np.array([-0.45, -0.25, -0.10], dtype=np.float64)

    diag = _ising_diagonal(4, h, j)
    sv_np = _evolve_qaoa_statevector(4, diag, gammas, betas)
    probs_np = np.abs(sv_np) ** 2

    ansatz = qaoa_ansatz(cost_operator=ham, reps=3)
    gp, bp = _partition_qaoa_parameters(ansatz)
    bind = {**{gp[i]: float(gammas[i]) for i in range(3)}, **{bp[i]: float(betas[i]) for i in range(3)}}
    sv_qk = Statevector.from_instruction(ansatz.assign_parameters(bind)).data
    probs_qk = np.abs(sv_qk) ** 2

    assert np.max(np.abs(probs_np - probs_qk)) < 1e-12


def test_exact_milp_solver_140_vars_and_explicit_qaoa_ceiling() -> None:
    """Exact MILP handles 140+ variables without QAOA metadata; qaoa rejects N=15."""
    n = 140
    vars_140 = [f"x{i}" for i in range(n)]
    lin_140 = [float((i % 5) - 1) for i in range(n)]
    quad_140 = [(i, i + 1, 2.0 if i % 2 == 0 else -1.5) for i in range(n - 1)]
    cons_140 = [{"type": "mutex", "indices": [0, 1]}, {"type": "exact_k", "indices": [2, 3, 4], "k": 1}]

    res_auto = optimize_decision_space(
        variables=vars_140,
        linear_weights=lin_140,
        quadratic_interactions=quad_140,
        hard_constraints=cons_140,
    )
    assert res_auto["status"] == "ok"
    assert res_auto["solver"] == "milp_exact"
    assert "qaoa" not in res_auto
    assert res_auto["milp"]["proven_optimal"] is True
    assert res_auto["top_states"][0]["constraints_satisfied"] is True

    res_qaoa_15 = optimize_decision_space(
        variables=[f"v{i}" for i in range(15)],
        linear_weights=[1.0] * 15,
        solver="qaoa",
    )
    assert res_qaoa_15["status"] == "error"
    assert res_qaoa_15["error_type"] == "validation_error"
    assert res_qaoa_15["field"] == "variables"

    res_bad_solver = optimize_decision_space(
        variables=["a", "b"],
        linear_weights=[1.0, 2.0],
        solver="invalid",
    )
    assert res_bad_solver["status"] == "error"
    assert res_bad_solver["field"] == "solver"

    res_auto_small = optimize_decision_space(
        variables=["a", "b", "c"],
        linear_weights=[1.0, 2.0, 3.0],
    )
    assert res_auto_small["status"] == "ok"
    assert res_auto_small["solver"] == "milp_exact"
    assert "qaoa" not in res_auto_small


def test_exact_milp_detects_infeasible_constraints() -> None:
    """Infeasible hard constraints return a structured validation error under MILP."""
    res = optimize_decision_space(
        variables=["a", "b"],
        linear_weights=[1.0, 1.0],
        hard_constraints=[
            {"type": "mutex", "indices": [0, 1]},
            {"type": "exact_k", "indices": [0, 1], "k": 2},
        ],
        solver="milp",
    )
    assert res["status"] == "error"
    assert res["error_type"] == "validation_error"
    assert res["field"] == "hard_constraints"


def test_sensitivity_clearly_stable_problem() -> None:
    """Clearly separated optimum has all firm variables and 1.0 stability."""
    res = optimize_decision_space(
        variables=["postgres", "sqlite", "redis", "cdn"],
        linear_weights=[5.0, 1.0, 3.0, 2.0],
        quadratic_interactions=[(0, 2, 4.0), (0, 3, 2.0)],
        hard_constraints=[
            {"type": "exact_k", "indices": [0, 1], "k": 1},
            {"type": "requires", "if_index": 2, "then_index": 0},
        ],
        seed=42,
        solver="milp",
        sensitivity_runs=200,
    )
    assert res["status"] == "ok"
    assert res["top_states"][0]["selected"] == ["postgres", "redis", "cdn"]
    sens = res["sensitivity"]
    assert list(sens.keys())[:2] == ["firm_variables", "uncertain_variables"]
    assert "fragile" not in sens
    assert sens["solver"] == "milp_exact"
    assert sens["requested_runs"] == 200
    assert sens["completed_runs"] == 200
    assert sens["timed_out"] is False
    assert sens["partial_sample"] is False
    assert sens["sample_note"] is None
    assert sens["firm_variables"] == ["cdn", "postgres", "redis", "sqlite"]
    assert sens["uncertain_variables"] == []
    assert sens["stability"] == pytest.approx(1.0)
    assert sens["most_common_alternative"] is None
    assert all(rate == pytest.approx(1.0) for rate in sens["variable_match_rate"].values())


def test_sensitivity_near_tied_problem_reports_uncertain_vars() -> None:
    """Near-tied competing choices are labeled uncertain while fixed ones stay firm."""
    res = optimize_decision_space(
        variables=["option_a", "option_b", "addon"],
        linear_weights=[3.05, 3.0, 0.0],
        quadratic_interactions=[(0, 2, 0.5), (1, 2, 0.5)],
        hard_constraints=[{"type": "exact_k", "indices": [0, 1], "k": 1}],
        seed=42,
        solver="milp",
        sensitivity_runs=200,
    )
    assert res["status"] == "ok"
    assert res["top_states"][0]["assignment"]["option_a"] == "SELECTED (1)"
    sens = res["sensitivity"]
    assert list(sens.keys())[:2] == ["firm_variables", "uncertain_variables"]
    assert "fragile" not in sens
    assert sens["solver"] == "milp_exact"
    assert sens["requested_runs"] == 200
    assert sens["completed_runs"] == 200
    assert sens["timed_out"] is False
    assert sens["partial_sample"] is False
    assert sens["stability"] < 0.80
    assert sens["firm_variables"] == ["addon"]
    assert set(sens["uncertain_variables"]) == {"option_a", "option_b"}
    assert sens["variable_match_rate"]["option_a"] < 0.80
    assert sens["variable_match_rate"]["option_b"] < 0.80
    assert sens["variable_match_rate"]["addon"] == pytest.approx(1.0)
    alt = sens["most_common_alternative"]
    assert alt is not None
    assert alt["selected"] == ["option_b", "addon"]
    assert alt["count"] > 0


def test_sensitivity_large_low_stability_mostly_firm() -> None:
    """100-var problem with 4 near-tied pairs has low whole-answer stability yet >=90 firm vars."""
    n = 100
    variables = [f"v{i}" for i in range(n)]
    linear = [5.0 if i < 92 else 3.0 for i in range(n)]
    constraints: list[dict[str, Any]] = []
    # Four independent near-tied exact_k=1 pairs at indices (92,93)..(98,99)
    for pair_idx in range(4):
        a = 92 + 2 * pair_idx
        b = a + 1
        linear[a] = 3.05
        linear[b] = 3.0
        constraints.append({"type": "exact_k", "indices": [a, b], "k": 1})

    res = optimize_decision_space(
        variables=variables,
        linear_weights=linear,
        hard_constraints=constraints,
        seed=42,
        solver="milp",
        sensitivity_runs=200,
    )
    assert res["status"] == "ok"
    sens = res["sensitivity"]
    assert list(sens.keys())[:2] == ["firm_variables", "uncertain_variables"]
    assert "fragile" not in sens
    assert sens["completed_runs"] == 200
    assert sens["partial_sample"] is False
    # All 4 independent pairs must stay put simultaneously (~0.5^4 ≈ 6%).
    assert sens["stability"] < 0.25
    assert len(sens["firm_variables"]) == 92
    assert len(sens["uncertain_variables"]) == 8
    assert all(sens["variable_match_rate"][f"v{i}"] == pytest.approx(1.0) for i in range(92))


def test_sensitivity_default_off_and_time_limit_partial_sample() -> None:
    """sensitivity_runs defaults to 0; tiny time limit flags a partial sample."""
    res_default = optimize_decision_space(
        variables=["a", "b"],
        linear_weights=[2.0, 1.0],
        solver="milp",
    )
    assert res_default["status"] == "ok"
    assert res_default["sensitivity"] is None

    res_limited = optimize_decision_space(
        variables=[f"v{i}" for i in range(40)],
        linear_weights=[float((i % 5) - 1) for i in range(40)],
        quadratic_interactions=[(i, i + 1, 1.5 if i % 2 == 0 else -1.5) for i in range(39)],
        hard_constraints=[{"type": "exact_k", "indices": [0, 1, 2], "k": 1}],
        solver="milp",
        sensitivity_runs=200,
        sensitivity_time_limit_s=0.05,
    )
    assert res_limited["status"] == "ok"
    sens = res_limited["sensitivity"]
    assert sens["requested_runs"] == 200
    assert sens["completed_runs"] < 200
    assert sens["timed_out"] is True
    assert sens["partial_sample"] is True
    assert sens["sample_note"] is not None
    assert "partial sample" in sens["sample_note"].lower()

    res_bad = optimize_decision_space(
        variables=["a", "b"],
        linear_weights=[1.0, 2.0],
        sensitivity_runs=-1,
    )
    assert res_bad["status"] == "error"
    assert res_bad["field"] == "sensitivity_runs"


def test_qaoa_hardware_missing_token_and_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """qaoa_hardware fails cleanly without token env var and enforces N <= 14."""
    monkeypatch.delenv("IBM_QUANTUM_TOKEN", raising=False)
    monkeypatch.delenv("QISKIT_IBM_TOKEN", raising=False)
    res_no_tok = optimize_decision_space(
        variables=["a", "b", "c"],
        linear_weights=[1.0, 2.0, 3.0],
        solver="qaoa_hardware",
        qaoa_reps=1,
    )
    assert res_no_tok["status"] == "error"
    assert res_no_tok["error_type"] == "validation_error"
    assert res_no_tok["field"] == "solver"

    res_15 = optimize_decision_space(
        variables=[f"v{i}" for i in range(15)],
        linear_weights=[1.0] * 15,
        solver="qaoa_hardware",
    )
    assert res_15["status"] == "error"
    assert res_15["field"] == "variables"

    res_bad_reps = optimize_decision_space(
        variables=["a", "b"],
        linear_weights=[1.0, 2.0],
        solver="qaoa_hardware",
        qaoa_reps=0,
    )
    assert res_bad_reps["status"] == "error"
    assert res_bad_reps["field"] == "qaoa_reps"


def test_qaoa_hardware_dry_run_and_submit_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dry-run transpiles without submitting; submit compares hw vs sim vs random vs MILP."""
    import sys
    import types
    from qiskit.providers.fake_provider import GenericBackendV2

    fake_backend = GenericBackendV2(num_qubits=6, seed=42)
    fake_backend.name = "fake_ibm_test"
    fake_status = types.SimpleNamespace(pending_jobs=3)
    fake_backend.status = lambda: fake_status  # type: ignore[method-assign]

    submitted_calls: list[tuple[int, int | None]] = []

    class _FakeService:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["token"] == "test-token-never-logged"

        def least_busy(self, **kwargs: Any) -> Any:
            return fake_backend

        def backend(self, name: str) -> Any:
            return fake_backend

    class _FakeCountsReg:
        def __init__(self, counts: dict[str, int]) -> None:
            self._counts = counts

        def get_counts(self) -> dict[str, int]:
            return self._counts

    class _FakeJob:
        def job_id(self) -> str:
            return "mock-job-123"

        def result(self) -> list[Any]:
            # Optimal bitstring for [1, 2, 3, -1] unconstrained is x=[1,1,1,0] -> little-endian "0111".
            counts = {"0111": 500, "0000": 500}
            return [types.SimpleNamespace(data=types.SimpleNamespace(meas=_FakeCountsReg(counts)))]

    class _FakeSamplerV2:
        def __init__(self, mode: Any = None, options: Any = None) -> None:
            assert mode is fake_backend

        def run(self, pubs: list[Any], *, shots: int | None = None, dry_run: bool = False) -> _FakeJob:
            submitted_calls.append((len(pubs), shots))
            return _FakeJob()

    fake_mod = types.ModuleType("qiskit_ibm_runtime")
    fake_mod.QiskitRuntimeService = _FakeService  # type: ignore[attr-defined]
    fake_mod.SamplerV2 = _FakeSamplerV2  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qiskit_ibm_runtime", fake_mod)
    monkeypatch.setenv("IBM_QUANTUM_TOKEN", "test-token-never-logged")

    # 1. Default hardware_dry_run=True must NOT submit any job.
    dry = optimize_decision_space(
        variables=["a", "b", "c", "d"],
        linear_weights=[1.0, 2.0, 3.0, -1.0],
        solver="qaoa_hardware",
        qaoa_reps=1,
        shots=1000,
        seed=42,
    )
    assert dry["status"] == "ok"
    assert dry["solver"] == "qaoa_hardware_dry_run"
    assert dry["hardware"]["submitted"] is False
    assert dry["hardware"]["backend"] == "fake_ibm_test"
    assert dry["hardware"]["isa_depth"] > 0
    assert dry["hardware"]["two_qubit_gate_count"] >= 0
    assert dry["comparison"]["milp_optimal_score"] == pytest.approx(6.0)
    assert dry["comparison"]["optimal_prob_random"] == pytest.approx(1.0 / 16.0)
    assert dry["comparison"]["optimal_prob_hardware"] is None
    assert submitted_calls == []

    # 2. hardware_dry_run=False submits exactly 1 final circuit.
    live = optimize_decision_space(
        variables=["a", "b", "c", "d"],
        linear_weights=[1.0, 2.0, 3.0, -1.0],
        solver="qaoa_hardware",
        qaoa_reps=1,
        shots=1000,
        seed=42,
        hardware_dry_run=False,
    )
    assert live["status"] == "ok"
    assert live["solver"] == "qaoa_hardware"
    assert live["hardware"]["submitted"] is True
    assert live["hardware"]["job_id"] == "mock-job-123"
    assert submitted_calls == [(1, 1000)]
    comp = live["comparison"]
    assert comp["optimal_prob_hardware"] == pytest.approx(0.5)
    assert comp["hardware_matches_milp"] is True
    assert comp["hardware_vs_random"] == pytest.approx(8.0)


def test_mcp_server_registers_tool() -> None:
    """FastMCP server exposes 'optimize_decision_space' tool."""
    assert mcp.name == "quantum-state-optimizer"
    # Verify tool registration works across mcp 1.x and 2.x internal registries.
    tool_manager = getattr(mcp, "_tool_manager", None)
    assert tool_manager is not None
    tools = tool_manager.list_tools()
    assert any(t.name == "optimize_decision_space" for t in tools)
