"""Production-ready FastMCP server for binary decision optimization.

Defaults to exact HiGHS MILP (McCormick linearization, up to 500 binary
variables). Optional ``solver="qaoa"`` runs a classical statevector simulation
of a QAOA ansatz (reps=3, up to 14 variables) with COBYLA and CVaR (alpha=0.25);
QAOA here is a classical simulation with no speed or quality advantage over MILP.
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from typing import Any

import numpy as np
from mcp.server.fastmcp import FastMCP
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import qaoa_ansatz
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp, minimize

logger = logging.getLogger("quantum-state-optimizer")
# Prevent Qiskit transpiler pass timings from spamming stderr under FastMCP logging.
logging.getLogger("qiskit").setLevel(logging.WARNING)
logging.getLogger("qiskit_aer").setLevel(logging.WARNING)

MAX_QAOA_QUBITS = 14
MAX_QUBITS = 500
VALID_SOLVERS = {"auto", "qaoa", "milp", "qaoa_hardware"}
MAX_QAOA_REPS = 5
WEIGHT_MIN = -10.0
WEIGHT_MAX = 10.0
PENALTY_WEIGHT = 50.0
QAOA_REPS = 3
COBYLA_MAXITER = 120
CVAR_ALPHA = 0.25
DEFAULT_SHOTS = 4096
DEFAULT_SEED = 42
TOP_K_STATES = 3
DEFAULT_SENSITIVITY_RUNS = 0
MAX_SENSITIVITY_RUNS = 1000
SENSITIVITY_PERTURBATION = 0.25
DEFAULT_SENSITIVITY_TIME_LIMIT_S = 10.0
FIRM_MATCH_THRESHOLD = 0.80

mcp = FastMCP("quantum-state-optimizer")


def _round_clean(value: float, digits: int = 6) -> float:
    """Round a float and normalize signed negative zero to 0.0."""
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


class InputValidationError(ValueError):
    """Structured validation error returned cleanly to MCP callers."""

    def __init__(
        self,
        message: str,
        field: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.field = field
        self.details = details or {}


def _is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    """Return True if value is a finite int/float and not a bool."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_index(value: Any, num_vars: int, field: str) -> int:
    """Validate a single variable index is an integer within [0, num_vars - 1]."""
    if not _is_strict_int(value):
        raise InputValidationError(
            f"Expected an integer index for '{field}', got {type(value).__name__}.",
            field=field,
            details={"value": repr(value)},
        )
    if value < 0 or value >= num_vars:
        raise InputValidationError(
            f"Index {value} in '{field}' is out of bounds for {num_vars} variables "
            f"(valid range: 0..{num_vars - 1}).",
            field=field,
            details={"index": value, "valid_range": [0, num_vars - 1]},
        )
    return value


def _validate_index_list(
    indices: Any,
    num_vars: int,
    field: str,
    min_len: int,
) -> list[int]:
    """Validate a list of unique variable indices."""
    if not isinstance(indices, list):
        raise InputValidationError(
            f"Expected a list of integers for '{field}'.",
            field=field,
            details={"got_type": type(indices).__name__},
        )
    if len(indices) < min_len:
        raise InputValidationError(
            f"'{field}' requires at least {min_len} index(es), got {len(indices)}.",
            field=field,
            details={"min_len": min_len, "actual_len": len(indices)},
        )
    validated: list[int] = []
    seen: set[int] = set()
    for pos, raw_idx in enumerate(indices):
        idx = _validate_index(raw_idx, num_vars, f"{field}[{pos}]")
        if idx in seen:
            raise InputValidationError(
                f"Duplicate index {idx} found in '{field}'.",
                field=field,
                details={"duplicate_index": idx},
            )
        seen.add(idx)
        validated.append(idx)
    return validated


def _validate_inputs(
    variables: list[str],
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]] | list[list[float]] | None,
    hard_constraints: list[dict[str, Any]] | None,
    shots: int,
    seed: int,
) -> tuple[
    list[str],
    list[float],
    list[tuple[int, int, float]],
    list[dict[str, Any]],
    int,
    int,
]:
    """Validate all tool arguments and return normalized Python structures."""
    if not isinstance(variables, list) or len(variables) == 0:
        raise InputValidationError(
            "'variables' must be a non-empty list of unique variable names.",
            field="variables",
        )
    num_vars = len(variables)
    if num_vars > MAX_QUBITS:
        raise InputValidationError(
            f"Number of variables ({num_vars}) exceeds the {MAX_QUBITS}-qubit ceiling.",
            field="variables",
            details={"num_variables": num_vars, "max_qubits": MAX_QUBITS},
        )

    clean_vars: list[str] = []
    seen_names: set[str] = set()
    for i, name in enumerate(variables):
        if not isinstance(name, str) or not name.strip():
            raise InputValidationError(
                f"'variables[{i}]' must be a non-empty string.",
                field=f"variables[{i}]",
                details={"value": repr(name)},
            )
        stripped = name.strip()
        if stripped in seen_names:
            raise InputValidationError(
                f"Duplicate variable name '{stripped}' at variables[{i}]. "
                "Variable names must be unique.",
                field=f"variables[{i}]",
                details={"duplicate_name": stripped},
            )
        seen_names.add(stripped)
        clean_vars.append(stripped)

    if not isinstance(linear_weights, list) or len(linear_weights) != num_vars:
        actual = len(linear_weights) if isinstance(linear_weights, list) else None
        raise InputValidationError(
            f"'linear_weights' length ({actual}) must match 'variables' length ({num_vars}).",
            field="linear_weights",
            details={"expected_length": num_vars, "actual_length": actual},
        )

    clean_linear: list[float] = []
    for i, w in enumerate(linear_weights):
        if not _is_strict_number(w):
            raise InputValidationError(
                f"'linear_weights[{i}]' must be a finite number.",
                field=f"linear_weights[{i}]",
                details={"value": repr(w)},
            )
        wf = float(w)
        if wf < WEIGHT_MIN or wf > WEIGHT_MAX:
            raise InputValidationError(
                f"'linear_weights[{i}]' ({wf}) must be within [{WEIGHT_MIN}, {WEIGHT_MAX}].",
                field=f"linear_weights[{i}]",
                details={"value": wf, "bounds": [WEIGHT_MIN, WEIGHT_MAX]},
            )
        clean_linear.append(wf)

    raw_quad = [] if quadratic_interactions is None else quadratic_interactions
    if not isinstance(raw_quad, list):
        raise InputValidationError(
            "'quadratic_interactions' must be a list of [idx_a, idx_b, weight] triples.",
            field="quadratic_interactions",
            details={"got_type": type(raw_quad).__name__},
        )

    clean_quad: list[tuple[int, int, float]] = []
    for pos, item in enumerate(raw_quad):
        item_field = f"quadratic_interactions[{pos}]"
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise InputValidationError(
                f"'{item_field}' must be a 3-element tuple/list [idx_a, idx_b, weight].",
                field=item_field,
                details={"value": repr(item)},
            )
        raw_a, raw_b, raw_w = item
        idx_a = _validate_index(raw_a, num_vars, f"{item_field}[0]")
        idx_b = _validate_index(raw_b, num_vars, f"{item_field}[1]")
        if idx_a == idx_b:
            raise InputValidationError(
                f"Self-interaction ({idx_a}, {idx_b}) in '{item_field}' is not allowed; "
                "add standalone effects to 'linear_weights' instead.",
                field=item_field,
                details={"idx_a": idx_a, "idx_b": idx_b},
            )
        if not _is_strict_number(raw_w):
            raise InputValidationError(
                f"Weight in '{item_field}[2]' must be a finite number.",
                field=f"{item_field}[2]",
                details={"value": repr(raw_w)},
            )
        wf = float(raw_w)
        if wf < WEIGHT_MIN or wf > WEIGHT_MAX:
            raise InputValidationError(
                f"Weight {wf} in '{item_field}[2]' must be within [{WEIGHT_MIN}, {WEIGHT_MAX}].",
                field=f"{item_field}[2]",
                details={"value": wf, "bounds": [WEIGHT_MIN, WEIGHT_MAX]},
            )
        clean_quad.append((idx_a, idx_b, wf))

    raw_constraints = [] if hard_constraints is None else hard_constraints
    if not isinstance(raw_constraints, list):
        raise InputValidationError(
            "'hard_constraints' must be a list of constraint objects.",
            field="hard_constraints",
            details={"got_type": type(raw_constraints).__name__},
        )

    clean_constraints: list[dict[str, Any]] = []
    for pos, rule in enumerate(raw_constraints):
        c_field = f"hard_constraints[{pos}]"
        if not isinstance(rule, dict):
            raise InputValidationError(
                f"'{c_field}' must be a dict object.",
                field=c_field,
                details={"got_type": type(rule).__name__},
            )
        c_type = rule.get("type")
        if c_type == "mutex":
            extra = sorted(set(rule.keys()) - {"type", "indices"})
            if extra:
                raise InputValidationError(
                    f"Unexpected key(s) {extra} in mutex constraint '{c_field}'. "
                    "Allowed keys: ['type', 'indices'].",
                    field=c_field,
                    details={"unexpected_keys": extra},
                )
            indices = _validate_index_list(
                rule.get("indices"), num_vars, f"{c_field}.indices", min_len=2
            )
            clean_constraints.append({"type": "mutex", "indices": indices})
        elif c_type == "exact_k":
            extra = sorted(set(rule.keys()) - {"type", "indices", "k"})
            if extra:
                raise InputValidationError(
                    f"Unexpected key(s) {extra} in exact_k constraint '{c_field}'. "
                    "Allowed keys: ['type', 'indices', 'k'].",
                    field=c_field,
                    details={"unexpected_keys": extra},
                )
            indices = _validate_index_list(
                rule.get("indices"), num_vars, f"{c_field}.indices", min_len=1
            )
            if "k" not in rule or not _is_strict_int(rule["k"]):
                raise InputValidationError(
                    f"'{c_field}.k' must be an integer.",
                    field=f"{c_field}.k",
                    details={"value": repr(rule.get("k"))},
                )
            k_val = int(rule["k"])
            if k_val < 0 or k_val > len(indices):
                raise InputValidationError(
                    f"'{c_field}.k' ({k_val}) must be between 0 and len(indices) ({len(indices)}).",
                    field=f"{c_field}.k",
                    details={"k": k_val, "max_k": len(indices)},
                )
            clean_constraints.append({"type": "exact_k", "indices": indices, "k": k_val})
        elif c_type == "requires":
            extra = sorted(set(rule.keys()) - {"type", "if_index", "then_index"})
            if extra:
                raise InputValidationError(
                    f"Unexpected key(s) {extra} in requires constraint '{c_field}'. "
                    "Allowed keys: ['type', 'if_index', 'then_index'].",
                    field=c_field,
                    details={"unexpected_keys": extra},
                )
            if_idx = _validate_index(rule.get("if_index"), num_vars, f"{c_field}.if_index")
            then_idx = _validate_index(rule.get("then_index"), num_vars, f"{c_field}.then_index")
            if if_idx == then_idx:
                raise InputValidationError(
                    f"'{c_field}' has identical if_index and then_index ({if_idx}).",
                    field=c_field,
                    details={"if_index": if_idx, "then_index": then_idx},
                )
            clean_constraints.append(
                {"type": "requires", "if_index": if_idx, "then_index": then_idx}
            )
        else:
            raise InputValidationError(
                f"Unsupported constraint type {c_type!r} in '{c_field}'. "
                "Supported types: 'mutex', 'exact_k', 'requires'.",
                field=f"{c_field}.type",
                details={"value": repr(c_type)},
            )

    if not _is_strict_int(shots) or shots < 1:
        raise InputValidationError(
            f"'shots' must be a positive integer, got {shots!r}.",
            field="shots",
            details={"value": repr(shots)},
        )

    if not _is_strict_int(seed) or seed < 0:
        raise InputValidationError(
            f"'seed' must be a non-negative integer, got {seed!r}.",
            field="seed",
            details={"value": repr(seed)},
        )

    return clean_vars, clean_linear, clean_quad, clean_constraints, shots, seed


def build_qubo(
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]],
    hard_constraints: list[dict[str, Any]],
    penalty_weight: float = PENALTY_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct upper-triangular objective and penalized QUBO matrices.

    Maximizing f(x) = sum_i w_i x_i + sum_{a,b} J_{ab} x_a x_b is equivalent
    to minimizing E(x) = x^T Q_obj x, where Q_obj[i, i] = -w_i and
    Q_obj[i, j] = -sum J_{ij} (i < j). Hard constraints add non-negative
    algebraic penalty polynomials scaled by ``penalty_weight``.

    Returns:
        Tuple of ``(q_objective, q_penalized, penalty_offset)``.
    """
    n = len(linear_weights)
    q_obj = np.zeros((n, n), dtype=np.float64)
    for i, w in enumerate(linear_weights):
        q_obj[i, i] = -float(w)

    for a, b, w in quadratic_interactions:
        i, j = (a, b) if a < b else (b, a)
        q_obj[i, j] += -float(w)

    q_total = q_obj.copy()
    penalty_offset = 0.0

    for rule in hard_constraints:
        c_type = rule["type"]
        if c_type == "mutex":
            # For binary x_i, sum_{i<j in S} x_i x_j = C(sum x_i, 2), which is 0
            # when at most one variable in S is 1 and >= 1 otherwise.
            sorted_idx = sorted(rule["indices"])
            for p_pos in range(len(sorted_idx)):
                i = sorted_idx[p_pos]
                for q_pos in range(p_pos + 1, len(sorted_idx)):
                    j = sorted_idx[q_pos]
                    q_total[i, j] += penalty_weight
        elif c_type == "exact_k":
            # (sum_{i in S} x_i - k)^2 = sum_i (1 - 2k) x_i + 2 sum_{i<j} x_i x_j + k^2
            sorted_idx = sorted(rule["indices"])
            k = rule["k"]
            linear_coeff = penalty_weight * (1.0 - 2.0 * k)
            for i in sorted_idx:
                q_total[i, i] += linear_coeff
            for p_pos in range(len(sorted_idx)):
                i = sorted_idx[p_pos]
                for q_pos in range(p_pos + 1, len(sorted_idx)):
                    j = sorted_idx[q_pos]
                    q_total[i, j] += 2.0 * penalty_weight
            penalty_offset += penalty_weight * float(k * k)
        elif c_type == "requires":
            # x_a * (1 - x_b) = x_a - x_a x_b, positive iff x_a=1 and x_b=0.
            a = rule["if_index"]
            b = rule["then_index"]
            q_total[a, a] += penalty_weight
            i, j = (a, b) if a < b else (b, a)
            q_total[i, j] += -penalty_weight

    return q_obj, q_total, penalty_offset


def qubo_to_ising(
    q_matrix: np.ndarray,
    qubo_offset: float = 0.0,
) -> tuple[SparsePauliOp, np.ndarray, dict[tuple[int, int], float], float, bool]:
    """Convert an upper-triangular QUBO matrix to a Qiskit SparsePauliOp Ising Hamiltonian.

    Substitutes x_i = (1 - z_i) / 2 with z_i in {+1, -1} so that:
        x^T Q x + qubo_offset = sum_i h_i z_i + sum_{i<j} J_ij z_i z_j + ising_offset.

    Pauli strings follow Qiskit's little-endian convention where qubit i sits at
    character position (N - 1 - i).

    Returns:
        Tuple of ``(hamiltonian, h_fields, j_couplings, ising_offset, is_trivial)``.
    """
    n = q_matrix.shape[0]
    h = np.zeros(n, dtype=np.float64)
    j_couplings: dict[tuple[int, int], float] = {}
    ising_offset = float(qubo_offset)

    for i in range(n):
        qii = float(q_matrix[i, i])
        if qii != 0.0:
            ising_offset += 0.5 * qii
            h[i] += -0.5 * qii

    for i in range(n):
        for j in range(i + 1, n):
            qij = float(q_matrix[i, j])
            if qij != 0.0:
                ising_offset += 0.25 * qij
                h[i] += -0.25 * qij
                h[j] += -0.25 * qij
                j_couplings[(i, j)] = 0.25 * qij

    pauli_terms: list[tuple[str, float]] = []
    for i in range(n):
        if abs(h[i]) > 1e-12:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            pauli_terms.append(("".join(chars), float(h[i])))

    for (i, j), coeff in j_couplings.items():
        if abs(coeff) > 1e-12:
            chars = ["I"] * n
            chars[n - 1 - i] = "Z"
            chars[n - 1 - j] = "Z"
            pauli_terms.append(("".join(chars), float(coeff)))

    if not pauli_terms:
        return (
            SparsePauliOp.from_list([("I" * n, 0.0)]),
            h,
            j_couplings,
            ising_offset,
            True,
        )

    return SparsePauliOp.from_list(pauli_terms), h, j_couplings, ising_offset, False


def _ising_diagonal(
    num_vars: int,
    h_fields: np.ndarray,
    j_couplings: dict[tuple[int, int], float],
) -> np.ndarray:
    """Compute diagonal eigenvalues of the traceless Ising Hamiltonian in Qiskit basis order."""
    dim = 1 << num_vars
    basis = np.arange(dim, dtype=np.int64)
    diag = np.zeros(dim, dtype=np.float64)

    z_cache: dict[int, np.ndarray] = {}
    for i in range(num_vars):
        if abs(h_fields[i]) > 1e-12:
            z_i = 1.0 - 2.0 * ((basis >> i) & 1)
            z_cache[i] = z_i
            diag += h_fields[i] * z_i

    for (i, j), coeff in j_couplings.items():
        if abs(coeff) > 1e-12:
            if i not in z_cache:
                z_cache[i] = 1.0 - 2.0 * ((basis >> i) & 1)
            if j not in z_cache:
                z_cache[j] = 1.0 - 2.0 * ((basis >> j) & 1)
            diag += coeff * z_cache[i] * z_cache[j]

    return diag


def _extract_param_index(param_name: str) -> int:
    """Parse integer layer index from a Qiskit Parameter name like 'γ[2]'."""
    match = re.search(r"\[(\d+)\]", param_name)
    if match:
        return int(match.group(1))
    match_tail = re.search(r"(\d+)$", param_name)
    return int(match_tail.group(1)) if match_tail else 0


def _partition_qaoa_parameters(ansatz: QuantumCircuit) -> tuple[list[Any], list[Any]]:
    """Split QAOA ansatz parameters into ordered (gamma_params, beta_params)."""
    gamma_params: list[Any] = []
    beta_params: list[Any] = []
    for param in ansatz.parameters:
        lower = param.name.lower()
        if "γ" in param.name or "gamma" in lower:
            gamma_params.append(param)
        elif "β" in param.name or "beta" in lower:
            beta_params.append(param)
        else:
            raise RuntimeError(f"Unexpected QAOA ansatz parameter name: {param.name!r}")

    gamma_params.sort(key=lambda p: _extract_param_index(p.name))
    beta_params.sort(key=lambda p: _extract_param_index(p.name))
    return gamma_params, beta_params


def _cvar_energy(
    probs: np.ndarray,
    sorted_diag: np.ndarray,
    sort_order: np.ndarray,
    alpha: float,
) -> float:
    """Compute Conditional Value at Risk (CVaR_alpha) over the lowest energy tail.

    Optimizing the lower ``alpha`` quantile prevents heavy constraint-penalty
    outliers (P = 50.0) from flattening the feasible-subspace objective gradient
    (Barkoutsos et al., Quantum 4, 256, 2020).
    """
    p_sorted = probs[sort_order]
    cum_prob = 0.0
    weighted_sum = 0.0
    for prob, energy in zip(p_sorted, sorted_diag):
        if cum_prob >= alpha:
            break
        take = min(float(prob), alpha - cum_prob)
        weighted_sum += take * float(energy)
        cum_prob += take
    return float(weighted_sum / alpha)


def evaluate_state(
    bits: list[int],
    variables: list[str],
    q_obj: np.ndarray,
    q_total: np.ndarray,
    penalty_offset: float,
    hard_constraints: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact classical objective score, penalty cost, and constraint checks."""
    x = np.asarray(bits, dtype=np.float64)
    objective_score = float(-(x @ q_obj @ x))
    qubo_energy = float(x @ q_total @ x + penalty_offset)
    penalty_cost = float(qubo_energy - (-objective_score))

    violated: list[dict[str, Any]] = []
    for idx, rule in enumerate(hard_constraints):
        c_type = rule["type"]
        if c_type == "mutex":
            active = [i for i in rule["indices"] if bits[i] == 1]
            if len(active) > 1:
                violated.append(
                    {
                        "constraint_index": idx,
                        "type": "mutex",
                        "indices": rule["indices"],
                        "active_indices": active,
                        "active_variables": [variables[i] for i in active],
                    }
                )
        elif c_type == "exact_k":
            active = [i for i in rule["indices"] if bits[i] == 1]
            if len(active) != rule["k"]:
                violated.append(
                    {
                        "constraint_index": idx,
                        "type": "exact_k",
                        "indices": rule["indices"],
                        "required_k": rule["k"],
                        "actual_k": len(active),
                        "active_variables": [variables[i] for i in active],
                    }
                )
        elif c_type == "requires":
            a = rule["if_index"]
            b = rule["then_index"]
            if bits[a] == 1 and bits[b] == 0:
                violated.append(
                    {
                        "constraint_index": idx,
                        "type": "requires",
                        "if_index": a,
                        "then_index": b,
                        "reason": f"'{variables[a]}' is SELECTED (1) but required '{variables[b]}' is EXCLUDED (0).",
                    }
                )

    assignment = {
        variables[i]: ("SELECTED (1)" if bits[i] == 1 else "EXCLUDED (0)")
        for i in range(len(variables))
    }
    selected = [variables[i] for i, bit in enumerate(bits) if bit == 1]
    excluded = [variables[i] for i, bit in enumerate(bits) if bit == 0]

    return {
        "objective_score": _round_clean(objective_score),
        "qubo_energy": _round_clean(qubo_energy),
        "penalty_cost": _round_clean(penalty_cost),
        "constraints_satisfied": len(violated) == 0,
        "violated_constraints": violated,
        "assignment": assignment,
        "selected": selected,
        "excluded": excluded,
    }


def _evolve_qaoa_statevector(
    num_vars: int,
    diag_energies: np.ndarray,
    gammas: np.ndarray,
    betas: np.ndarray,
) -> np.ndarray:
    """Compute the exact QAOA statevector for H_cost diagonal and X-mixer layers.

    Mathematically identical to ``qaoa_ansatz(cost_operator=H, reps=p)``:
    initializes |+>^N, then applies exp(-i * gamma_l * H) followed by
    exp(-i * beta_l * X_q) = cos(beta_l) I - i sin(beta_l) X on every qubit q
    in Qiskit little-endian order (stride 2^q).
    """
    dim = 1 << num_vars
    psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
    for gamma, beta in zip(gammas, betas):
        psi *= np.exp(-1j * float(gamma) * diag_energies)
        c = math.cos(float(beta))
        s = -1j * math.sin(float(beta))
        for q in range(num_vars):
            view = psi.reshape(-1, 2, 1 << q)
            a = view[:, 0, :].copy()
            b = view[:, 1, :]
            view[:, 0, :] = c * a + s * b
            view[:, 1, :] = s * a + c * b
    return psi


def _optimize_qaoa_sim(
    num_vars: int,
    hamiltonian: SparsePauliOp,
    h_fields: np.ndarray,
    j_couplings: dict[tuple[int, int], float],
    ising_offset: float,
    is_trivial: bool,
    shots: int,
    seed: int,
    reps: int = QAOA_REPS,
) -> tuple[dict[str, int], dict[str, Any], np.ndarray, list[float], list[float]]:
    """Optimize QAOA angles locally and return counts, meta, exact probs, and angles."""
    rng = np.random.default_rng(seed)

    if is_trivial:
        dim = 1 << num_vars
        probs = np.full(dim, 1.0 / dim, dtype=np.float64)
        sample_counts = rng.multinomial(shots, probs)
        counts = {
            format(idx, f"0{num_vars}b"): int(cnt)
            for idx, cnt in enumerate(sample_counts)
            if cnt > 0
        }
        zeros = [0.0] * reps
        meta = {
            "reps": reps,
            "optimizer": "COBYLA",
            "maxiter": COBYLA_MAXITER,
            "objective": "CVaR",
            "cvar_alpha": CVAR_ALPHA,
            "backend": "numpy_statevector",
            "converged": True,
            "optimal_energy": _round_clean(ising_offset),
            "optimal_cvar_energy": _round_clean(ising_offset),
            "iterations": 0,
            "parameters": {"gamma": zeros, "beta": zeros},
            "hamiltonian_terms": 0,
            "hamiltonian_scale": 1.0,
            "ising_offset": _round_clean(ising_offset),
            "note": "Zero Hamiltonian detected; sampled uniform superposition.",
        }
        return counts, meta, probs, zeros, zeros

    # Scale gamma inversely with the Hamiltonian's max coefficient magnitude so
    # COBYLA optimizes in an O(1) regime even when hard penalties equal 50.0.
    coeffs = np.abs(np.real(hamiltonian.coeffs))
    ham_scale = float(np.max(coeffs)) if coeffs.size > 0 else 1.0
    if ham_scale < 1e-9:
        ham_scale = 1.0

    # Linear adiabatic-ramp initialization (Zhou et al., PRX 2020):
    # qaoa_ansatz prepares |+>^N (the ground state of -X) and applies
    # exp(-i * gamma * H_cost) followed by exp(-i * beta * X), so minimizing
    # H_cost requires opposite signs (gamma > 0, beta < 0).
    gamma_init = np.array(
        [((layer + 1) / reps) * 1.5 for layer in range(reps)], dtype=np.float64
    )
    beta_init = np.array(
        [-(1.0 - (layer + 0.5) / reps) * 0.5 for layer in range(reps)],
        dtype=np.float64,
    )
    if seed != DEFAULT_SEED:
        gamma_init = np.clip(gamma_init + rng.normal(0.0, 0.08, size=reps), 0.05, math.pi)
        beta_init = np.clip(
            beta_init + rng.normal(0.0, 0.08, size=reps), -math.pi / 2.0, -0.05
        )

    x0 = np.concatenate([gamma_init, beta_init])
    diag_energies = _ising_diagonal(num_vars, h_fields, j_couplings)
    sort_order = np.argsort(diag_energies)
    sorted_diag = diag_energies[sort_order]

    eval_count = 0

    def _state_probs(u: np.ndarray) -> np.ndarray:
        gammas = u[:reps] / ham_scale
        betas = u[reps:]
        sv = _evolve_qaoa_statevector(num_vars, diag_energies, gammas, betas)
        return sv.real * sv.real + sv.imag * sv.imag

    def cvar_objective(u: np.ndarray) -> float:
        nonlocal eval_count
        eval_count += 1
        probs = _state_probs(u)
        return _cvar_energy(probs, sorted_diag, sort_order, CVAR_ALPHA)

    opt_result = minimize(
        cvar_objective,
        x0=x0,
        method="COBYLA",
        options={"maxiter": COBYLA_MAXITER, "rhobeg": 0.35, "tol": 1e-4},
    )

    best_u = np.asarray(opt_result.x, dtype=np.float64)
    final_probs = _state_probs(best_u)
    prob_sum = float(np.sum(final_probs))
    if prob_sum > 0.0:
        final_probs = final_probs / prob_sum
    expected_energy = float(np.dot(final_probs, diag_energies)) + ising_offset
    optimal_cvar = float(opt_result.fun) + ising_offset

    optimal_gamma = [float(best_u[i] / ham_scale) for i in range(reps)]
    optimal_beta = [float(best_u[reps + i]) for i in range(reps)]

    # Deterministic Born-rule sampling matching Qiskit little-endian bitstrings.
    sample_counts = rng.multinomial(shots, final_probs)
    counts = {
        format(idx, f"0{num_vars}b"): int(cnt)
        for idx, cnt in enumerate(sample_counts)
        if cnt > 0
    }

    meta = {
        "reps": reps,
        "optimizer": "COBYLA",
        "maxiter": COBYLA_MAXITER,
        "objective": "CVaR",
        "cvar_alpha": CVAR_ALPHA,
        "backend": "numpy_statevector",
        "converged": bool(opt_result.success),
        "optimal_energy": _round_clean(expected_energy),
        "optimal_cvar_energy": _round_clean(optimal_cvar),
        "iterations": int(eval_count),
        "parameters": {
            "gamma": [_round_clean(val) for val in optimal_gamma],
            "beta": [_round_clean(val) for val in optimal_beta],
        },
        "hamiltonian_terms": len(hamiltonian),
        "hamiltonian_scale": _round_clean(ham_scale),
        "ising_offset": _round_clean(ising_offset),
    }
    return counts, meta, final_probs, optimal_gamma, optimal_beta


def _run_qaoa(
    num_vars: int,
    hamiltonian: SparsePauliOp,
    h_fields: np.ndarray,
    j_couplings: dict[tuple[int, int], float],
    ising_offset: float,
    is_trivial: bool,
    shots: int,
    seed: int,
    reps: int = QAOA_REPS,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Optimize QAOA with COBYLA (CVaR alpha=0.25) and sample shots."""
    counts, meta, _, _, _ = _optimize_qaoa_sim(
        num_vars=num_vars,
        hamiltonian=hamiltonian,
        h_fields=h_fields,
        j_couplings=j_couplings,
        ising_offset=ising_offset,
        is_trivial=is_trivial,
        shots=shots,
        seed=seed,
        reps=reps,
    )
    return counts, meta


def _load_ibm_credentials() -> tuple[str, str | None, str]:
    """Read IBM Quantum credentials strictly from environment variables."""
    token = (
        os.environ.get("IBM_QUANTUM_TOKEN", "").strip()
        or os.environ.get("QISKIT_IBM_TOKEN", "").strip()
    )
    if not token:
        raise InputValidationError(
            "IBM Quantum token not found. Set IBM_QUANTUM_TOKEN (or QISKIT_IBM_TOKEN) "
            "in the environment before using solver='qaoa_hardware'.",
            field="solver",
            details={"expected_env_vars": ["IBM_QUANTUM_TOKEN", "QISKIT_IBM_TOKEN"]},
        )
    instance = (
        os.environ.get("IBM_QUANTUM_INSTANCE", "").strip()
        or os.environ.get("QISKIT_IBM_INSTANCE", "").strip()
        or None
    )
    channel = (
        os.environ.get("IBM_QUANTUM_CHANNEL", "").strip()
        or os.environ.get("QISKIT_IBM_CHANNEL", "").strip()
        or "ibm_quantum_platform"
    )
    return token, instance, channel


def _build_qaoa_circuit(
    hamiltonian: SparsePauliOp,
    reps: int,
    optimal_gamma: list[float],
    optimal_beta: list[float],
) -> QuantumCircuit:
    """Build and bind the final measured QAOA circuit for hardware execution."""
    ansatz = qaoa_ansatz(cost_operator=hamiltonian, reps=reps)
    gamma_params, beta_params = _partition_qaoa_parameters(ansatz)
    optimal_bind = {
        **{gamma_params[i]: float(optimal_gamma[i]) for i in range(reps)},
        **{beta_params[i]: float(optimal_beta[i]) for i in range(reps)},
    }
    circuit = ansatz.assign_parameters(optimal_bind)
    circuit.measure_all()
    return circuit


def _compute_optimal_mask(
    num_vars: int,
    q_obj: np.ndarray,
    hard_constraints: list[dict[str, Any]],
    milp_optimal_score: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute boolean masks for all feasible and globally optimal basis states."""
    dim = 1 << num_vars
    basis = np.arange(dim, dtype=np.int64)
    x_mat = (
        (basis[:, None] >> np.arange(num_vars, dtype=np.int64)) & 1
    ).astype(np.float64)
    obj_scores = -((x_mat @ q_obj) * x_mat).sum(axis=1)

    feasible = np.ones(dim, dtype=bool)
    for rule in hard_constraints:
        c_type = rule["type"]
        if c_type == "mutex":
            feasible &= x_mat[:, rule["indices"]].sum(axis=1) <= 1.0 + 1e-9
        elif c_type == "exact_k":
            feasible &= np.abs(x_mat[:, rule["indices"]].sum(axis=1) - rule["k"]) <= 1e-9
        elif c_type == "requires":
            a = rule["if_index"]
            b = rule["then_index"]
            feasible &= ~((x_mat[:, a] > 0.5) & (x_mat[:, b] < 0.5))

    opt_mask = feasible & (np.abs(obj_scores - milp_optimal_score) <= 1e-6)
    return feasible, opt_mask, int(opt_mask.sum())


def _counts_optimal_probability(counts: dict[str, int], opt_mask: np.ndarray) -> float:
    """Fraction of measured shots landing on a feasible globally optimal state."""
    total = sum(int(v) for v in counts.values())
    if total == 0:
        return 0.0
    hits = 0
    for q_bitstring, cnt in counts.items():
        clean = q_bitstring.replace(" ", "")
        basis_idx = int(clean, 2)
        if basis_idx < opt_mask.shape[0] and opt_mask[basis_idx]:
            hits += int(cnt)
    return float(hits / total)


def _rank_sampled_counts(
    counts: dict[str, int],
    clean_vars: list[str],
    q_obj: np.ndarray,
    q_total: np.ndarray,
    penalty_offset: float,
    clean_constraints: list[dict[str, Any]],
    total_shots: int,
) -> list[dict[str, Any]]:
    """Rank ALL sampled Qiskit little-endian counts by validity then objective score."""
    num_vars = len(clean_vars)
    q_items = list(counts.items())
    q_keys = [k.replace(" ", "") for k, _ in q_items]
    cnt_arr = np.array([int(c) for _, c in q_items], dtype=np.int64)
    basis_idx = np.array([int(k, 2) for k in q_keys], dtype=np.int64)
    x_mat = (
        (basis_idx[:, None] >> np.arange(num_vars, dtype=np.int64)) & 1
    ).astype(np.float64)
    obj_scores = -((x_mat @ q_obj) * x_mat).sum(axis=1)

    valid_mask = np.ones(len(q_items), dtype=bool)
    for rule in clean_constraints:
        c_type = rule["type"]
        if c_type == "mutex":
            valid_mask &= x_mat[:, rule["indices"]].sum(axis=1) <= 1.0 + 1e-9
        elif c_type == "exact_k":
            valid_mask &= np.abs(x_mat[:, rule["indices"]].sum(axis=1) - rule["k"]) <= 1e-9
        elif c_type == "requires":
            a = rule["if_index"]
            b = rule["then_index"]
            valid_mask &= ~((x_mat[:, a] > 0.5) & (x_mat[:, b] < 0.5))

    order = sorted(
        range(len(q_items)),
        key=lambda idx: (
            not bool(valid_mask[idx]),
            -_round_clean(float(obj_scores[idx])),
            -int(cnt_arr[idx]),
            q_keys[idx][::-1],
        ),
    )[:TOP_K_STATES]

    top_states: list[dict[str, Any]] = []
    for rank, idx in enumerate(order, start=1):
        clean_qiskit = q_keys[idx]
        var_bitstring = clean_qiskit[::-1]
        count = int(cnt_arr[idx])
        bits = [int(ch) for ch in var_bitstring]
        eval_info = evaluate_state(
            bits=bits,
            variables=clean_vars,
            q_obj=q_obj,
            q_total=q_total,
            penalty_offset=penalty_offset,
            hard_constraints=clean_constraints,
        )
        top_states.append(
            {
                "rank": rank,
                "bitstring": var_bitstring,
                "qiskit_bitstring": clean_qiskit,
                "probability": round(count / max(total_shots, 1), 6),
                "counts": count,
                **eval_info,
            }
        )
    return top_states


def _circuit_metrics(circuit: QuantumCircuit) -> dict[str, Any]:
    """Count exact circuit depth, 2-qubit gates, 1-qubit gates, and op histogram."""
    two_q = 0
    one_q = 0
    for inst in circuit.data:
        nq = inst.operation.num_qubits
        name = inst.operation.name
        if nq == 2:
            two_q += 1
        elif nq == 1 and name not in ("measure", "barrier"):
            one_q += 1
    op_counts = {str(k): int(v) for k, v in sorted(circuit.count_ops().items())}
    return {
        "depth": int(circuit.depth()),
        "two_qubit_gate_count": two_q,
        "one_qubit_gate_count": one_q,
        "op_counts": op_counts,
    }


def _extract_sampler_counts(pub_result: Any) -> dict[str, int]:
    """Extract classical counts dict from a SamplerV2 pub result."""
    data_bin = pub_result.data
    if hasattr(data_bin, "meas"):
        return dict(data_bin.meas.get_counts())
    for key in data_bin.keys():
        reg = getattr(data_bin, key)
        if hasattr(reg, "get_counts"):
            return dict(reg.get_counts())
    raise RuntimeError("Could not locate measurement counts register in SamplerV2 result.")


def _build_milp_model(
    num_vars: int,
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]],
    hard_constraints: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, Bounds, LinearConstraint | None, list[tuple[int, int, float]], int]:
    """Build reusable sparse McCormick MILP matrices for binary quadratic maximization.

    - For J_ij > 0: y_ij <= x_i and y_ij <= x_j
    - For J_ij < 0: x_i + x_j - y_ij <= 1 and y_ij >= 0
    Hard constraints are enforced natively as exact linear constraints.
    """
    pair_weights: dict[tuple[int, int], float] = {}
    for a, b, w in quadratic_interactions:
        if w == 0.0:
            continue
        i, j = (a, b) if a < b else (b, a)
        pair_weights[(i, j)] = pair_weights.get((i, j), 0.0) + float(w)

    pairs = [(i, j, w) for (i, j), w in sorted(pair_weights.items()) if abs(w) > 1e-12]
    num_pairs = len(pairs)
    total_vars = num_vars + num_pairs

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

    return c, integrality, bounds, constraints, pairs, r


def _solve_exact_milp(
    num_vars: int,
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]],
    hard_constraints: list[dict[str, Any]],
    time_limit: float = 30.0,
) -> tuple[list[int], dict[str, Any]]:
    """Solve binary quadratic maximization exactly using SciPy HiGHS MILP."""
    c, integrality, bounds, constraints, pairs, num_constraints = _build_milp_model(
        num_vars=num_vars,
        linear_weights=linear_weights,
        quadratic_interactions=quadratic_interactions,
        hard_constraints=hard_constraints,
    )
    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"mip_rel_gap": 0.0, "time_limit": time_limit},
    )
    if res.status == 2:
        raise InputValidationError(
            "Hard constraints are infeasible (no valid binary assignment exists).",
            field="hard_constraints",
            details={"milp_status": int(res.status), "milp_message": str(res.message)},
        )
    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS MILP failed (status={res.status}): {res.message}")

    bits = [int(round(res.x[i])) for i in range(num_vars)]
    meta = {
        "backend": "scipy.optimize.milp (HiGHS)",
        "linearization": "McCormick",
        "auxiliary_variables": len(pairs),
        "linear_constraints": num_constraints,
        "status": "optimal" if res.status == 0 else f"status_{res.status}",
        "proven_optimal": res.status == 0,
    }
    return bits, meta


def _run_sensitivity_analysis(
    orig_bits: list[int],
    variables: list[str],
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]],
    hard_constraints: list[dict[str, Any]],
    runs: int,
    seed: int,
    time_limit_s: float,
    perturbation: float = SENSITIVITY_PERTURBATION,
) -> dict[str, Any]:
    """Re-solve with HiGHS MILP under seeded +/-25% perturbations of nonzero weights.

    Hard constraints are never varied. Because (1 + u) in [0.75, 1.25] is
    strictly positive, nonzero quadratic coefficients keep their original signs,
    so the prebuilt sparse McCormick constraint matrix remains exact across all
    perturbed runs.
    """
    t0 = time.perf_counter()
    num_vars = len(variables)
    base_c, integrality, bounds, constraints, pairs, _ = _build_milp_model(
        num_vars=num_vars,
        linear_weights=linear_weights,
        quadratic_interactions=quadratic_interactions,
        hard_constraints=hard_constraints,
    )
    total_vars = base_c.shape[0]
    nonzero_mask = np.abs(base_c) > 1e-12
    num_nonzero = int(nonzero_mask.sum())

    orig_vec = np.zeros(total_vars, dtype=np.float64)
    orig_vec[:num_vars] = orig_bits
    for k, (i, j, _) in enumerate(pairs):
        orig_vec[num_vars + k] = float(orig_bits[i] * orig_bits[j])

    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    stable_count = 0
    completed_runs = 0
    timed_out = False
    match_counts = np.zeros(num_vars, dtype=np.int64)
    alt_counts: dict[str, int] = {}

    for _ in range(runs):
        remaining = time_limit_s - (time.perf_counter() - t0)
        if remaining <= 0.0:
            timed_out = True
            break

        if num_nonzero > 0:
            factors = np.ones(total_vars, dtype=np.float64)
            factors[nonzero_mask] = 1.0 + rng.uniform(
                -perturbation, perturbation, size=num_nonzero
            )
            perturbed_c = base_c * factors
        else:
            perturbed_c = base_c

        res = milp(
            c=perturbed_c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"mip_rel_gap": 0.0, "time_limit": max(remaining, 0.01)},
        )
        if res.status != 0 or res.x is None:
            timed_out = True
            break

        completed_runs += 1
        orig_obj = -float(np.dot(perturbed_c, orig_vec))
        best_obj = -float(res.fun)
        if orig_obj >= best_obj - 1e-9:
            stable_count += 1
            match_counts += 1
        else:
            alt_bits = [int(round(res.x[i])) for i in range(num_vars)]
            for i in range(num_vars):
                if alt_bits[i] == orig_bits[i]:
                    match_counts[i] += 1
            alt_key = "".join(str(b) for b in alt_bits)
            alt_counts[alt_key] = alt_counts.get(alt_key, 0) + 1

    partial_sample = bool(timed_out)
    sample_note = (
        f"Based on a partial sample ({completed_runs} of {runs} runs completed before time limit)."
        if partial_sample
        else None
    )

    if completed_runs == 0:
        return {
            "firm_variables": [],
            "uncertain_variables": [],
            "stability": None,
            "partial_sample": partial_sample,
            "sample_note": sample_note,
            "completed_runs": 0,
            "requested_runs": runs,
            "timed_out": timed_out,
            "time_limit_s": time_limit_s,
            "solver": "milp_exact",
            "perturbation_fraction": perturbation,
            "seed": seed,
            "variable_match_rate": {},
            "most_common_alternative": None,
        }

    stability = stable_count / completed_runs
    var_match_rate = {
        variables[i]: _round_clean(int(match_counts[i]) / completed_runs)
        for i in range(num_vars)
    }
    firm_vars = sorted(
        name for name, rate in var_match_rate.items() if rate >= FIRM_MATCH_THRESHOLD
    )
    uncertain_vars = [
        name
        for name, rate in sorted(
            var_match_rate.items(), key=lambda item: (item[1], item[0])
        )
        if rate < FIRM_MATCH_THRESHOLD
    ]

    most_common_alt: dict[str, Any] | None = None
    if alt_counts:
        alt_bitstr, alt_cnt = sorted(
            alt_counts.items(), key=lambda item: (-item[1], item[0])
        )[0]
        alt_bits_list = [int(ch) for ch in alt_bitstr]
        most_common_alt = {
            "bitstring": alt_bitstr,
            "count": int(alt_cnt),
            "fraction_of_runs": _round_clean(alt_cnt / completed_runs),
            "selected": [variables[i] for i, b in enumerate(alt_bits_list) if b == 1],
            "excluded": [variables[i] for i, b in enumerate(alt_bits_list) if b == 0],
        }

    return {
        "firm_variables": firm_vars,
        "uncertain_variables": uncertain_vars,
        "stability": _round_clean(stability),
        "partial_sample": partial_sample,
        "sample_note": sample_note,
        "completed_runs": completed_runs,
        "requested_runs": runs,
        "timed_out": timed_out,
        "time_limit_s": time_limit_s,
        "solver": "milp_exact",
        "perturbation_fraction": perturbation,
        "seed": seed,
        "variable_match_rate": var_match_rate,
        "most_common_alternative": most_common_alt,
    }


@mcp.tool()
def optimize_decision_space(
    variables: list[str],
    linear_weights: list[float],
    quadratic_interactions: list[tuple[int, int, float]] | None = None,
    hard_constraints: list[dict[str, Any]] | None = None,
    shots: int = DEFAULT_SHOTS,
    seed: int = DEFAULT_SEED,
    solver: str = "auto",
    sensitivity_runs: int = DEFAULT_SENSITIVITY_RUNS,
    sensitivity_time_limit_s: float = DEFAULT_SENSITIVITY_TIME_LIMIT_S,
    qaoa_reps: int = QAOA_REPS,
    hardware_backend: str | None = None,
    hardware_dry_run: bool = True,
) -> dict[str, Any]:
    """Optimize a binary decision problem via exact HiGHS MILP (default) or QAOA.

    Default ``solver="auto"`` always runs ``milp_exact`` (up to 500 variables).
    ``solver="qaoa"`` runs a classical NumPy statevector simulation of QAOA
    (up to 14 variables), which offers no advantage over MILP.
    ``solver="qaoa_hardware"`` is opt-in: optimizes angles in the simulator,
    transpiles only the final circuit for an IBM Quantum backend (token read
    from ``IBM_QUANTUM_TOKEN`` or ``QISKIT_IBM_TOKEN`` env var), and returns
    dry-run circuit metrics when ``hardware_dry_run=True`` (the default).

    Args:
        variables: Up to 500 unique binary decision variable names (0=Excluded, 1=Selected).
            MILP supports up to 500 variables; ``qaoa`` / ``qaoa_hardware`` support up to 14.
        linear_weights: Standalone value for selecting each variable, each in [-10.0, 10.0].
        quadratic_interactions: Optional pairwise interactions [idx_a, idx_b, weight]
            with weight in [-10.0, 10.0] (positive=synergy, negative=conflict).
        hard_constraints: Optional strict rules:
            - {"type": "mutex", "indices": [0, 1, ...]} (at most one is 1)
            - {"type": "exact_k", "indices": [0, 1, ...], "k": 1} (exactly k are 1)
            - {"type": "requires", "if_index": 1, "then_index": 0} (if 1 then 0)
        shots: Measurement shots for ``qaoa`` / ``qaoa_hardware`` (default: 4096).
        seed: Deterministic seed for QAOA sampling and sensitivity perturbations (default: 42).
        solver: "auto" (always ``milp_exact``), "milp", "qaoa", or "qaoa_hardware".
        sensitivity_runs: Seeded MILP re-solves (0..1000) varying each nonzero linear
            and quadratic weight independently by up to +/-25% while keeping hard
            constraints fixed (default: 0; pass 200 for architecture, strategy, and
            debugging decisions). Note: on Max-Cut encodings, sensitivity varies
            node (linear) and edge (quadratic) terms independently, so its results
            are not meaningful for Max-Cut.
        sensitivity_time_limit_s: Wall-clock time limit in seconds for sensitivity runs (default: 10.0).
        qaoa_reps: Number of QAOA layers for ``qaoa`` / ``qaoa_hardware`` (1..5, default: 3).
        hardware_backend: Optional IBM backend name (default: least-busy real backend).
        hardware_dry_run: When True (default), transpile and report backend/depth/2q-gates
            without submitting a QPU job. Set False only after reviewing the circuit.

    Returns:
        Structured dict naming the solver actually executed ("milp_exact", "qaoa",
        "qaoa_hardware_dry_run", or "qaoa_hardware"), or a structured JSON error.
    """
    if not isinstance(solver, str) or solver not in VALID_SOLVERS:
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": f"Invalid solver {solver!r}. Allowed values: {sorted(VALID_SOLVERS)}.",
            "field": "solver",
            "details": {"value": repr(solver), "allowed": sorted(VALID_SOLVERS)},
        }

    if not _is_strict_int(qaoa_reps) or qaoa_reps < 1 or qaoa_reps > MAX_QAOA_REPS:
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": (
                f"'qaoa_reps' must be an integer between 1 and {MAX_QAOA_REPS}, "
                f"got {qaoa_reps!r}."
            ),
            "field": "qaoa_reps",
            "details": {"value": repr(qaoa_reps), "bounds": [1, MAX_QAOA_REPS]},
        }

    if not isinstance(hardware_dry_run, bool):
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": f"'hardware_dry_run' must be a boolean, got {hardware_dry_run!r}.",
            "field": "hardware_dry_run",
            "details": {"value": repr(hardware_dry_run)},
        }

    if hardware_backend is not None and (
        not isinstance(hardware_backend, str) or not hardware_backend.strip()
    ):
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": "'hardware_backend' must be a non-empty backend name or None.",
            "field": "hardware_backend",
            "details": {"value": repr(hardware_backend)},
        }

    if (
        not _is_strict_int(sensitivity_runs)
        or sensitivity_runs < 0
        or sensitivity_runs > MAX_SENSITIVITY_RUNS
    ):
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": (
                f"'sensitivity_runs' must be an integer between 0 and {MAX_SENSITIVITY_RUNS}, "
                f"got {sensitivity_runs!r}."
            ),
            "field": "sensitivity_runs",
            "details": {"value": repr(sensitivity_runs), "bounds": [0, MAX_SENSITIVITY_RUNS]},
        }

    if not _is_strict_number(sensitivity_time_limit_s) or float(sensitivity_time_limit_s) <= 0.0:
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": (
                f"'sensitivity_time_limit_s' must be a positive finite number, "
                f"got {sensitivity_time_limit_s!r}."
            ),
            "field": "sensitivity_time_limit_s",
            "details": {"value": repr(sensitivity_time_limit_s)},
        }

    try:
        (
            clean_vars,
            clean_linear,
            clean_quad,
            clean_constraints,
            clean_shots,
            clean_seed,
        ) = _validate_inputs(
            variables=variables,
            linear_weights=linear_weights,
            quadratic_interactions=quadratic_interactions,
            hard_constraints=hard_constraints,
            shots=shots,
            seed=seed,
        )
    except InputValidationError as exc:
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": exc.message,
            "field": exc.field,
            "details": exc.details,
        }

    num_vars = len(clean_vars)
    if solver in ("qaoa", "qaoa_hardware") and num_vars > MAX_QAOA_QUBITS:
        return {
            "status": "error",
            "error_type": "validation_error",
            "message": (
                f"Number of variables ({num_vars}) exceeds the {MAX_QAOA_QUBITS}-qubit "
                f"ceiling for solver='{solver}'. Use solver='milp' or solver='auto'."
            ),
            "field": "variables",
            "details": {"num_variables": num_vars, "max_qaoa_qubits": MAX_QAOA_QUBITS},
        }

    chosen_solver = solver if solver in ("qaoa", "qaoa_hardware") else "milp_exact"

    q_obj, q_total, penalty_offset = build_qubo(
        linear_weights=clean_linear,
        quadratic_interactions=clean_quad,
        hard_constraints=clean_constraints,
        penalty_weight=PENALTY_WEIGHT,
    )

    if chosen_solver == "milp_exact":
        try:
            opt_bits, milp_meta = _solve_exact_milp(
                num_vars=num_vars,
                linear_weights=clean_linear,
                quadratic_interactions=clean_quad,
                hard_constraints=clean_constraints,
            )
        except InputValidationError as exc:
            return {
                "status": "error",
                "error_type": "validation_error",
                "message": exc.message,
                "field": exc.field,
                "details": exc.details,
            }
        except Exception as exc:
            logger.exception("MILP optimization failed")
            return {
                "status": "error",
                "error_type": "solver_error",
                "message": f"Exact MILP execution failed: {exc}",
                "field": None,
                "details": {"exception_type": type(exc).__name__},
            }

        var_bitstring = "".join(str(b) for b in opt_bits)
        eval_info = evaluate_state(
            bits=opt_bits,
            variables=clean_vars,
            q_obj=q_obj,
            q_total=q_total,
            penalty_offset=penalty_offset,
            hard_constraints=clean_constraints,
        )
        sensitivity_info: dict[str, Any] | None = None
        if sensitivity_runs > 0:
            sensitivity_info = _run_sensitivity_analysis(
                orig_bits=opt_bits,
                variables=clean_vars,
                linear_weights=clean_linear,
                quadratic_interactions=clean_quad,
                hard_constraints=clean_constraints,
                runs=sensitivity_runs,
                seed=clean_seed,
                time_limit_s=float(sensitivity_time_limit_s),
            )
        return {
            "status": "ok",
            "solver": "milp_exact",
            "num_variables": num_vars,
            "num_states": 1 << num_vars,
            "shots": None,
            "seed": clean_seed,
            "penalty_weight": 0.0,
            "constraints_count": len(clean_constraints),
            "milp": milp_meta,
            "top_states": [
                {
                    "rank": 1,
                    "bitstring": var_bitstring,
                    "qiskit_bitstring": var_bitstring[::-1],
                    "probability": 1.0,
                    "counts": None,
                    **eval_info,
                }
            ],
            "sensitivity": sensitivity_info,
        }

    if chosen_solver == "qaoa_hardware":
        try:
            token, instance, channel = _load_ibm_credentials()
        except InputValidationError as exc:
            return {
                "status": "error",
                "error_type": "validation_error",
                "message": exc.message,
                "field": exc.field,
                "details": exc.details,
            }

        try:
            # 1. Compute exact MILP optimum first so we never spend QPU time on infeasible inputs.
            milp_bits, milp_meta = _solve_exact_milp(
                num_vars=num_vars,
                linear_weights=clean_linear,
                quadratic_interactions=clean_quad,
                hard_constraints=clean_constraints,
            )
            milp_eval = evaluate_state(
                bits=milp_bits,
                variables=clean_vars,
                q_obj=q_obj,
                q_total=q_total,
                penalty_offset=penalty_offset,
                hard_constraints=clean_constraints,
            )
            milp_score = float(milp_eval["objective_score"])

            # 2. Optimize QAOA angles locally on the NumPy statevector simulator.
            hamiltonian, h_fields, j_couplings, ising_offset, is_trivial = qubo_to_ising(
                q_matrix=q_total,
                qubo_offset=penalty_offset,
            )
            sim_counts, qaoa_meta, sim_probs, opt_gamma, opt_beta = _optimize_qaoa_sim(
                num_vars=num_vars,
                hamiltonian=hamiltonian,
                h_fields=h_fields,
                j_couplings=j_couplings,
                ising_offset=ising_offset,
                is_trivial=is_trivial,
                shots=clean_shots,
                seed=clean_seed,
                reps=qaoa_reps,
            )
            _, opt_mask, num_opt_states = _compute_optimal_mask(
                num_vars=num_vars,
                q_obj=q_obj,
                hard_constraints=clean_constraints,
                milp_optimal_score=milp_score,
            )
            prob_random = num_opt_states / float(1 << num_vars)
            prob_sim_exact = float(sim_probs[opt_mask].sum())
            prob_sim_sampled = _counts_optimal_probability(sim_counts, opt_mask)
            sim_top_states = _rank_sampled_counts(
                counts=sim_counts,
                clean_vars=clean_vars,
                q_obj=q_obj,
                q_total=q_total,
                penalty_offset=penalty_offset,
                clean_constraints=clean_constraints,
                total_shots=clean_shots,
            )
            sim_matches_milp = bool(
                sim_top_states[0]["constraints_satisfied"]
                and abs(sim_top_states[0]["objective_score"] - milp_score) <= 1e-6
            )

            # 3. Build only the final bound circuit and transpile for the real IBM backend.
            final_circuit = _build_qaoa_circuit(
                hamiltonian=hamiltonian,
                reps=qaoa_reps,
                optimal_gamma=opt_gamma,
                optimal_beta=opt_beta,
            )
            logical_metrics = _circuit_metrics(final_circuit.decompose())

            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

            service = QiskitRuntimeService(
                channel=channel,
                token=token,
                instance=instance,
            )
            backend = (
                service.backend(hardware_backend.strip())
                if hardware_backend is not None
                else service.least_busy(
                    operational=True, simulator=False, min_num_qubits=num_vars
                )
            )
            pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
            isa_circuit = pm.run(final_circuit)
            isa_metrics = _circuit_metrics(isa_circuit)
            status_obj = backend.status()
            hw_info: dict[str, Any] = {
                "backend": backend.name,
                "backend_num_qubits": int(backend.num_qubits),
                "pending_jobs": getattr(status_obj, "pending_jobs", None),
                "channel": channel,
                "transpile_optimization_level": 3,
                "logical_depth": logical_metrics["depth"],
                "logical_two_qubit_gates": logical_metrics["two_qubit_gate_count"],
                "isa_depth": isa_metrics["depth"],
                "two_qubit_gate_count": isa_metrics["two_qubit_gate_count"],
                "one_qubit_gate_count": isa_metrics["one_qubit_gate_count"],
                "op_counts": isa_metrics["op_counts"],
                "submitted": False,
                "job_id": None,
            }

            comparison: dict[str, Any] = {
                "milp_optimal_score": _round_clean(milp_score),
                "milp_optimal_bitstring": "".join(str(b) for b in milp_bits),
                "milp_selected": milp_eval["selected"],
                "num_optimal_states": num_opt_states,
                "total_states": 1 << num_vars,
                "optimal_prob_random": _round_clean(prob_random),
                "optimal_prob_simulator_exact": _round_clean(prob_sim_exact),
                "optimal_prob_simulator_sampled": _round_clean(prob_sim_sampled),
                "optimal_prob_hardware": None,
                "simulator_vs_random": _round_clean(prob_sim_exact / prob_random)
                if prob_random > 0.0
                else None,
                "hardware_vs_random": None,
                "simulator_top_score": sim_top_states[0]["objective_score"],
                "simulator_matches_milp": sim_matches_milp,
                "hardware_top_score": None,
                "hardware_matches_milp": None,
            }

            if hardware_dry_run:
                return {
                    "status": "ok",
                    "solver": "qaoa_hardware_dry_run",
                    "num_variables": num_vars,
                    "num_states": 1 << num_vars,
                    "shots": clean_shots,
                    "seed": clean_seed,
                    "penalty_weight": PENALTY_WEIGHT,
                    "constraints_count": len(clean_constraints),
                    "qaoa": qaoa_meta,
                    "milp": milp_meta,
                    "hardware": hw_info,
                    "comparison": comparison,
                    "top_states": sim_top_states,
                    "sensitivity": None,
                }

            # 4. Submit ONLY the final transpiled circuit when hardware_dry_run=False.
            sampler = SamplerV2(mode=backend)
            job = sampler.run([isa_circuit], shots=clean_shots)
            hw_info["submitted"] = True
            hw_info["job_id"] = job.job_id()
            result = job.result()
            hw_counts = _extract_sampler_counts(result[0])
            total_hw_shots = sum(int(v) for v in hw_counts.values())
            prob_hw = _counts_optimal_probability(hw_counts, opt_mask)
            hw_top_states = _rank_sampled_counts(
                counts=hw_counts,
                clean_vars=clean_vars,
                q_obj=q_obj,
                q_total=q_total,
                penalty_offset=penalty_offset,
                clean_constraints=clean_constraints,
                total_shots=total_hw_shots,
            )
            hw_matches_milp = bool(
                hw_top_states[0]["constraints_satisfied"]
                and abs(hw_top_states[0]["objective_score"] - milp_score) <= 1e-6
            )
            comparison["optimal_prob_hardware"] = _round_clean(prob_hw)
            comparison["hardware_vs_random"] = (
                _round_clean(prob_hw / prob_random) if prob_random > 0.0 else None
            )
            comparison["hardware_top_score"] = hw_top_states[0]["objective_score"]
            comparison["hardware_matches_milp"] = hw_matches_milp

            return {
                "status": "ok",
                "solver": "qaoa_hardware",
                "num_variables": num_vars,
                "num_states": 1 << num_vars,
                "shots": total_hw_shots,
                "seed": clean_seed,
                "penalty_weight": PENALTY_WEIGHT,
                "constraints_count": len(clean_constraints),
                "qaoa": qaoa_meta,
                "milp": milp_meta,
                "hardware": hw_info,
                "comparison": comparison,
                "top_states": hw_top_states,
                "sensitivity": None,
            }
        except InputValidationError as exc:
            return {
                "status": "error",
                "error_type": "validation_error",
                "message": exc.message,
                "field": exc.field,
                "details": exc.details,
            }
        except Exception as exc:
            # Never leak credentials in error messages.
            msg = str(exc)
            if token:
                msg = msg.replace(token, "[REDACTED]")
            logger.exception("IBM hardware QAOA execution failed")
            return {
                "status": "error",
                "error_type": "solver_error",
                "message": f"IBM hardware QAOA failed: {msg}",
                "field": None,
                "details": {"exception_type": type(exc).__name__},
            }

    try:
        hamiltonian, h_fields, j_couplings, ising_offset, is_trivial = qubo_to_ising(
            q_matrix=q_total,
            qubo_offset=penalty_offset,
        )
        counts, qaoa_meta = _run_qaoa(
            num_vars=num_vars,
            hamiltonian=hamiltonian,
            h_fields=h_fields,
            j_couplings=j_couplings,
            ising_offset=ising_offset,
            is_trivial=is_trivial,
            shots=clean_shots,
            seed=clean_seed,
            reps=qaoa_reps,
        )
    except Exception as exc:
        logger.exception("QAOA optimization failed")
        return {
            "status": "error",
            "error_type": "solver_error",
            "message": f"Quantum solver execution failed: {exc}",
            "field": None,
            "details": {"exception_type": type(exc).__name__},
        }

    top_states = _rank_sampled_counts(
        counts=counts,
        clean_vars=clean_vars,
        q_obj=q_obj,
        q_total=q_total,
        penalty_offset=penalty_offset,
        clean_constraints=clean_constraints,
        total_shots=clean_shots,
    )

    sensitivity_info: dict[str, Any] | None = None
    if sensitivity_runs > 0:
        primary = top_states[0]
        if primary["constraints_satisfied"]:
            primary_bits = [int(ch) for ch in primary["bitstring"]]
            sensitivity_info = _run_sensitivity_analysis(
                orig_bits=primary_bits,
                variables=clean_vars,
                linear_weights=clean_linear,
                quadratic_interactions=clean_quad,
                hard_constraints=clean_constraints,
                runs=sensitivity_runs,
                seed=clean_seed,
                time_limit_s=float(sensitivity_time_limit_s),
            )
        else:
            sensitivity_info = {
                "firm_variables": [],
                "uncertain_variables": [],
                "stability": None,
                "partial_sample": False,
                "sample_note": None,
                "completed_runs": 0,
                "requested_runs": sensitivity_runs,
                "timed_out": False,
                "time_limit_s": float(sensitivity_time_limit_s),
                "solver": "milp_exact",
                "perturbation_fraction": SENSITIVITY_PERTURBATION,
                "seed": clean_seed,
                "variable_match_rate": {},
                "most_common_alternative": None,
                "note": "Primary state violated hard constraints; sensitivity analysis skipped.",
            }

    return {
        "status": "ok",
        "solver": "qaoa",
        "num_variables": num_vars,
        "num_states": 1 << num_vars,
        "shots": clean_shots,
        "seed": clean_seed,
        "penalty_weight": PENALTY_WEIGHT,
        "constraints_count": len(clean_constraints),
        "qaoa": qaoa_meta,
        "top_states": top_states,
        "sensitivity": sensitivity_info,
    }


if __name__ == "__main__":
    mcp.run()
