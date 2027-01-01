"""Generate and verify the frozen 30-problem word benchmark (20 dev + 10 held-out).

Rules enforced automatically by this generator:
- 24 plain-prose problems (NO numeric weights, NO jargon such as mutex,
  exact_k, requires, selected, excluded, linear, quadratic, QUBO, Ising).
- 6 quantitative/math problems (scale normalization, Max-Cut, weighted 2-SAT).
- Stratified split: 20 development (5 per domain: 16 prose + 4 quant) and
  10 held-out (3 arch, 2 debug, 3 strategy, 2 logic: 8 prose + 2 quant).
- Exact adversarial +/-25% perturbation proof: for EVERY feasible alternative
  state S != S*, the worst-case margin min_{w in +/-25%} (f(S*) - f(S)) > 0.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server import build_qubo, evaluate_state  # noqa: E402

FORBIDDEN_PROSE_PATTERN = re.compile(
    r"\b(mutex|exact_k|requires?|selected|excluded|qubo|ising|quadratic|linear|weight(?:s|ed)?)\b",
    re.IGNORECASE,
)
SIGNED_NUMBER_PATTERN = re.compile(r"[+\-]\s*\d")
DIGIT_PATTERN = re.compile(r"\d")


def _min_margin_under_25pct(
    opt_bits: list[int],
    alt_bits: list[int],
    lin: list[float],
    quad_map: dict[tuple[int, int], float],
    frac: float = 0.25,
) -> float:
    """Exact minimum of f(opt) - f(alt) over all w_k in [w_k - frac|w_k|, w_k + frac|w_k|]."""
    margin = 0.0
    for i, w in enumerate(lin):
        diff = opt_bits[i] - alt_bits[i]
        if diff == 0:
            continue
        delta = frac * abs(w)
        # To minimize diff * w_perturbed, pick w - delta if diff > 0 else w + delta.
        margin += diff * w - abs(diff) * delta

    for (a, b), w in quad_map.items():
        diff = (opt_bits[a] * opt_bits[b]) - (alt_bits[a] * alt_bits[b])
        if diff == 0:
            continue
        delta = frac * abs(w)
        margin += diff * w - abs(diff) * delta

    return margin


def verify_problem(prob: dict[str, Any]) -> None:
    """Verify prose purity, unique optimum, and exact +/-25% robustness."""
    if prob["style"] == "prose":
        prompt = prob["prompt"]
        bad_jargon = FORBIDDEN_PROSE_PATTERN.findall(prompt)
        assert not bad_jargon, f"{prob['id']}: forbidden jargon in prose prompt: {bad_jargon}"
        assert not SIGNED_NUMBER_PATTERN.search(prompt), (
            f"{prob['id']}: signed numeric weight found in prose prompt: {prompt}"
        )
        assert not DIGIT_PATTERN.search(prompt), (
            f"{prob['id']}: digit found in prose prompt (spell counts in words): {prompt}"
        )

    ref = prob["reference_encoding"]
    vars_list = ref["variables"]
    lin = [float(x) for x in ref["linear_weights"]]
    raw_quad = [tuple(x) for x in ref["quadratic_interactions"]]
    cons = ref["hard_constraints"]

    quad_map: dict[tuple[int, int], float] = {}
    for a, b, w in raw_quad:
        i, j = (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))
        quad_map[(i, j)] = quad_map.get((i, j), 0.0) + float(w)

    q_obj, q_tot, pen_off = build_qubo(lin, raw_quad, cons)

    feasible_states: list[tuple[list[int], float, set[str]]] = []
    for bits_t in itertools.product((0, 1), repeat=len(vars_list)):
        bits = list(bits_t)
        res = evaluate_state(bits, vars_list, q_obj, q_tot, pen_off, cons)
        if res["constraints_satisfied"]:
            feasible_states.append((bits, res["objective_score"], set(res["selected"])))

    assert feasible_states, f"{prob['id']}: no feasible state!"
    best_score = max(s for _, s, _ in feasible_states)
    optima = [(b, sel) for b, s, sel in feasible_states if abs(s - best_score) <= 1e-9]
    assert len(optima) == 1, f"{prob['id']}: expected unique optimum, got {optima}"
    opt_bits, opt_sel = optima[0]
    assert opt_sel == set(prob["expected_selected"]), (
        f"{prob['id']}: optimum {opt_sel} != expected {set(prob['expected_selected'])}"
    )

    worst_margin = float("inf")
    worst_alt: set[str] | None = None
    maxcut_edges = prob.get("maxcut_edges")
    if maxcut_edges is not None:
        # For Max-Cut, linear and quadratic weights are algebraically tied to the
        # underlying edge weights: cut(S) = sum_{(u,v) in E} w_uv * [x_u != x_v].
        for alt_bits, _, alt_sel in feasible_states:
            if alt_bits == opt_bits:
                continue
            m = 0.0
            for u, v, w in maxcut_edges:
                opt_cut = int(opt_bits[u] != opt_bits[v])
                alt_cut = int(alt_bits[u] != alt_bits[v])
                diff = opt_cut - alt_cut
                if diff != 0:
                    m += diff * w - abs(diff) * (0.25 * abs(w))
            if m < worst_margin:
                worst_margin = m
                worst_alt = alt_sel
        prob["perturbation_basis"] = "edge_weights_25pct"
    else:
        for alt_bits, _, alt_sel in feasible_states:
            if alt_bits == opt_bits:
                continue
            m = _min_margin_under_25pct(opt_bits, alt_bits, lin, quad_map, frac=0.25)
            if m < worst_margin:
                worst_margin = m
                worst_alt = alt_sel
        prob["perturbation_basis"] = "qubo_weights_25pct"

    assert worst_margin > 0.0, (
        f"{prob['id']}: NOT robust under adversarial +/-25% perturbation! "
        f"worst_margin={worst_margin:.4f} against {sorted(worst_alt or set())}"
    )

    prob["verified_reference_score"] = round(best_score, 4)
    prob["worst_case_25pct_margin"] = round(worst_margin, 4)
    prob["closest_runner_up"] = sorted(worst_alt) if worst_alt is not None else []


def main() -> None:
    problems: list[dict[str, Any]] = [
        # ==================== DEV: ARCHITECTURE (5 = 4 prose + 1 quant) ====================
        {
            "id": "w01_arch_stack_synergy",
            "split": "dev",
            "domain": "architecture",
            "style": "prose",
            "prompt": (
                "We are designing a greenfield web backend and need to decide which pieces to adopt "
                "from five candidates: Serverless compute, a Kubernetes cluster, PostgreSQL, Redis, "
                "and a global CDN. Serverless and Kubernetes solve the same job so we may pick at "
                "most one of them (dropping both is also technically allowed). Redis only makes "
                "sense if PostgreSQL is part of the stack. PostgreSQL is our core store and brings "
                "the biggest standalone value; Serverless is strongly preferred over Kubernetes "
                "thanks to low operational effort; Redis adds solid read-speed value and the CDN "
                "offers a modest speed boost. Serverless pairs very well with both PostgreSQL and "
                "the CDN, and PostgreSQL plus Redis form a particularly strong caching combination. "
                "Running Kubernetes alongside the CDN introduces minor routing friction. Which "
                "combination should we ship?"
            ),
            "concepts": [
                {"id": "serverless", "aliases": ["serverless", "lambda", "faas"]},
                {"id": "kubernetes", "aliases": ["kubernetes", "k8s"]},
                {"id": "postgresql", "aliases": ["postgres", "postgresql", "pg"]},
                {"id": "redis", "aliases": ["redis"]},
                {"id": "cdn", "aliases": ["cdn"]},
            ],
            "expected_selected": ["serverless", "postgresql", "redis", "cdn"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["serverless", "kubernetes"]},
                {"type": "requires", "if": "redis", "then": "postgresql"},
            ],
            "reference_encoding": {
                "variables": ["serverless", "kubernetes", "postgresql", "redis", "cdn"],
                "linear_weights": [3.5, 1.5, 4.0, 2.5, 1.5],
                "quadratic_interactions": [[0, 2, 2.5], [2, 3, 3.0], [0, 4, 2.0], [1, 4, -1.0]],
                "hard_constraints": [
                    {"type": "mutex", "indices": [0, 1]},
                    {"type": "requires", "if_index": 3, "then_index": 2},
                ],
            },
        },
        {
            "id": "w02_arch_exact_one_db",
            "split": "dev",
            "domain": "architecture",
            "style": "prose",
            "prompt": (
                "A reporting service must run on strictly one primary database chosen from "
                "PostgreSQL, MongoDB, or SQLite—no skipping and no running more than one. We can "
                "also optionally turn on Full-Text Search and a Read Replica. The Read Replica "
                "only works on top of PostgreSQL. On its own, PostgreSQL is clearly the strongest "
                "fit, MongoDB is acceptable, and SQLite is the weakest choice. Full-Text Search "
                "and the Read Replica each provide a modest benefit on their own. Adding the "
                "Read Replica alongside PostgreSQL yields a very strong scaling boost, and "
                "Full-Text Search also gives a small boost with PostgreSQL and a moderate boost "
                "with MongoDB. What setup should we choose?"
            ),
            "concepts": [
                {"id": "postgresql", "aliases": ["postgres", "postgresql", "pg"]},
                {"id": "mongodb", "aliases": ["mongo", "mongodb"]},
                {"id": "sqlite", "aliases": ["sqlite"]},
                {"id": "fulltext_search", "aliases": ["fulltext", "full_text", "search"]},
                {"id": "read_replica", "aliases": ["replica", "read_replica"]},
            ],
            "expected_selected": ["postgresql", "fulltext_search", "read_replica"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["postgresql", "mongodb", "sqlite"], "k": 1},
                {"type": "requires", "if": "read_replica", "then": "postgresql"},
            ],
            "reference_encoding": {
                "variables": ["postgresql", "mongodb", "sqlite", "fulltext_search", "read_replica"],
                "linear_weights": [4.0, 2.0, 1.0, 1.5, 1.5],
                "quadratic_interactions": [[1, 3, 2.0], [0, 3, 1.0], [0, 4, 3.5]],
                "hard_constraints": [
                    {"type": "exact_k", "indices": [0, 1, 2], "k": 1},
                    {"type": "requires", "if_index": 4, "then_index": 0},
                ],
            },
        },
        {
            "id": "w03_arch_skip_broker_allowed",
            "split": "dev",
            "domain": "architecture",
            "style": "prose",
            "prompt": (
                "We are shipping a lightweight desktop CLI tool and evaluating four optional "
                "add-ons: Kafka, RabbitMQ, Telemetry, and Auto-Updater. Kafka and RabbitMQ cannot "
                "both be bundled, though shipping neither is completely fine and actually avoids "
                "bloat. Both brokers carry heavy operational pain on their own—Kafka much worse "
                "than RabbitMQ—and neither brings enough upside to offset that pain. Auto-Updater "
                "is hugely valuable for users and Telemetry gives solid debugging insight. "
                "Telemetry works slightly better when a broker is present, yet nowhere near "
                "enough to justify installing either broker. Which add-ons should we include?"
            ),
            "concepts": [
                {"id": "kafka", "aliases": ["kafka"]},
                {"id": "rabbitmq", "aliases": ["rabbit", "rabbitmq"]},
                {"id": "telemetry", "aliases": ["telemetry"]},
                {"id": "auto_updater", "aliases": ["updater", "auto_updater"]},
            ],
            "expected_selected": ["telemetry", "auto_updater"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["kafka", "rabbitmq"]},
            ],
            "reference_encoding": {
                "variables": ["kafka", "rabbitmq", "telemetry", "auto_updater"],
                "linear_weights": [-4.0, -2.5, 2.5, 4.0],
                "quadratic_interactions": [[1, 2, 0.8], [0, 2, 0.5]],
                "hard_constraints": [{"type": "mutex", "indices": [0, 1]}],
            },
        },
        {
            "id": "w04_arch_chain_mesh",
            "split": "dev",
            "domain": "architecture",
            "style": "prose",
            "prompt": (
                "Consider four optional security and traffic features for an internal API: TLS, "
                "a Service Mesh, Mutual TLS, and Canary Rollouts. Mutual TLS depends on the "
                "Service Mesh, Canary Rollouts depend on the Service Mesh, and the Service Mesh "
                "itself depends on TLS being turned on first. TLS is clearly beneficial on its "
                "own, Mutual TLS and Canary Rollouts each add solid standalone value, while the "
                "Service Mesh has a mild maintenance cost alone. However, combining the Service "
                "Mesh with Mutual TLS unlocks a major security payoff, and combining it with "
                "Canary Rollouts unlocks a strong reliability payoff. Which features should we "
                "turn on?"
            ),
            "concepts": [
                {"id": "tls", "aliases": ["tls"]},
                {"id": "service_mesh", "aliases": ["mesh", "service_mesh", "servicemesh"]},
                {"id": "mutual_tls", "aliases": ["mutual_tls", "mtls", "mutualtls"]},
                {"id": "canary", "aliases": ["canary", "rollout"]},
            ],
            "expected_selected": ["tls", "service_mesh", "mutual_tls", "canary"],
            "expected_constraints": [
                {"type": "requires", "if": "mutual_tls", "then": "service_mesh"},
                {"type": "requires", "if": "service_mesh", "then": "tls"},
                {"type": "requires", "if": "canary", "then": "service_mesh"},
            ],
            "reference_encoding": {
                "variables": ["tls", "service_mesh", "mutual_tls", "canary"],
                "linear_weights": [3.0, -1.0, 2.5, 2.0],
                "quadratic_interactions": [[1, 2, 3.5], [1, 3, 2.5]],
                "hard_constraints": [
                    {"type": "requires", "if_index": 2, "then_index": 1},
                    {"type": "requires", "if_index": 1, "then_index": 0},
                    {"type": "requires", "if_index": 3, "then_index": 1},
                ],
            },
        },
        {
            "id": "w05_arch_two_tier_scale_norm",
            "split": "dev",
            "domain": "architecture",
            "style": "quantitative",
            "prompt": (
                "Score these architecture options (net annual benefit in thousands of dollars; "
                "normalize onto a small scale): choose strictly one compute platform from ECS "
                "(+30) or CloudRun (+40), and strictly one queue from SQS (+20) or PubSub (+30). "
                "Pairwise effects: CloudRun with PubSub adds +40 synergy, ECS with SQS adds +10 "
                "synergy, and CloudRun with SQS incurs a -10 integration penalty. Find the best "
                "pair."
            ),
            "concepts": [
                {"id": "ecs", "aliases": ["ecs"]},
                {"id": "cloudrun", "aliases": ["cloudrun", "cloud_run"]},
                {"id": "sqs", "aliases": ["sqs"]},
                {"id": "pubsub", "aliases": ["pubsub", "pub_sub"]},
            ],
            "expected_selected": ["cloudrun", "pubsub"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["ecs", "cloudrun"], "k": 1},
                {"type": "exact_k", "concepts": ["sqs", "pubsub"], "k": 1},
            ],
            "expected_linear_signs": {"ecs": "+", "cloudrun": "+", "sqs": "+", "pubsub": "+"},
            "expected_quad_signs": [["cloudrun", "pubsub", "+"], ["ecs", "sqs", "+"], ["cloudrun", "sqs", "-"]],
            "reference_encoding": {
                "variables": ["ecs", "cloudrun", "sqs", "pubsub"],
                "linear_weights": [3.0, 4.0, 2.0, 3.0],
                "quadratic_interactions": [[1, 3, 4.0], [0, 2, 1.0], [1, 2, -1.0]],
                "hard_constraints": [
                    {"type": "exact_k", "indices": [0, 1], "k": 1},
                    {"type": "exact_k", "indices": [2, 3], "k": 1},
                ],
            },
        },

        # ==================== DEV: DEBUGGING (5 = 5 prose) ====================
        {
            "id": "w06_debug_single_root_cause",
            "split": "dev",
            "domain": "debugging",
            "style": "prose",
            "prompt": (
                "Checkout latency surged right after a release, and trace evidence guarantees "
                "strictly one primary culprit out of four suspects: PoolExhaustion, BadIndex, "
                "StaleDNS, or GCFreeze. Slow-query plans point overwhelmingly to BadIndex. "
                "GCFreeze has modest supporting evidence, PoolExhaustion looks fairly weak, and "
                "StaleDNS is almost ruled out. There are no coupled effects between suspects. "
                "Which single suspect should we pinpoint?"
            ),
            "concepts": [
                {"id": "pool_exhaustion", "aliases": ["pool", "exhaustion"]},
                {"id": "bad_index", "aliases": ["index", "bad_index"]},
                {"id": "stale_dns", "aliases": ["dns", "stale_dns"]},
                {"id": "gc_freeze", "aliases": ["gc", "freeze", "garbage"]},
            ],
            "expected_selected": ["bad_index"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["pool_exhaustion", "bad_index", "stale_dns", "gc_freeze"], "k": 1},
            ],
            "reference_encoding": {
                "variables": ["pool_exhaustion", "bad_index", "stale_dns", "gc_freeze"],
                "linear_weights": [1.5, 4.5, 0.5, 2.5],
                "quadratic_interactions": [],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1, 2, 3], "k": 1}],
            },
        },
        {
            "id": "w07_debug_coupled_cascade",
            "split": "dev",
            "domain": "debugging",
            "style": "prose",
            "prompt": (
                "An outage investigation tracks four hypothesized faults: MemoryLeak, RetryStorm, "
                "AuthTimeout, and CacheStampede. Logs show MemoryLeak and AuthTimeout could not "
                "both be the trigger, so at most one of them happened (neither is also possible). "
                "RetryStorm could only explain the burst pattern if CacheStampede happened too. "
                "Individually, AuthTimeout and CacheStampede each look plausible, MemoryLeak looks "
                "moderately plausible, and RetryStorm looks weak alone. Together, CacheStampede "
                "and RetryStorm explain the traffic spike extraordinarily well, while AuthTimeout "
                "strongly contradicts CacheStampede. Which fault set gives the strongest explanation?"
            ),
            "concepts": [
                {"id": "memory_leak", "aliases": ["memory", "leak", "oom"]},
                {"id": "retry_storm", "aliases": ["retry", "storm"]},
                {"id": "auth_timeout", "aliases": ["auth", "timeout"]},
                {"id": "cache_stampede", "aliases": ["cache", "stampede"]},
            ],
            "expected_selected": ["memory_leak", "retry_storm", "cache_stampede"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["memory_leak", "auth_timeout"]},
                {"type": "requires", "if": "retry_storm", "then": "cache_stampede"},
            ],
            "reference_encoding": {
                "variables": ["memory_leak", "retry_storm", "auth_timeout", "cache_stampede"],
                "linear_weights": [2.0, 1.0, 2.5, 2.5],
                "quadratic_interactions": [[1, 3, 4.5], [2, 3, -3.5]],
                "hard_constraints": [
                    {"type": "mutex", "indices": [0, 2]},
                    {"type": "requires", "if_index": 1, "then_index": 3},
                ],
            },
        },
        {
            "id": "w08_debug_bisect_flags",
            "split": "dev",
            "domain": "debugging",
            "style": "prose",
            "prompt": (
                "A bug appeared after flipping four feature flags—FlagAlpha, FlagBeta, FlagGamma, "
                "and FlagDelta—and policy allows rolling back strictly two flags right now. "
                "FlagBeta looks slightly more suspicious on its own than FlagAlpha or FlagGamma, "
                "and FlagDelta looks least suspicious. However, traces reveal a massive hidden "
                "interaction between FlagAlpha and FlagGamma when both are enabled, making rolling "
                "them back together overwhelmingly the best bet. Meanwhile, FlagBeta and FlagDelta "
                "touch unrelated code paths and conflict as a hypothesis. Which two flags should "
                "be rolled back?"
            ),
            "concepts": [
                {"id": "flag_alpha", "aliases": ["alpha"]},
                {"id": "flag_beta", "aliases": ["beta"]},
                {"id": "flag_gamma", "aliases": ["gamma"]},
                {"id": "flag_delta", "aliases": ["delta"]},
            ],
            "expected_selected": ["flag_alpha", "flag_gamma"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["flag_alpha", "flag_beta", "flag_gamma", "flag_delta"], "k": 2},
            ],
            "reference_encoding": {
                "variables": ["flag_alpha", "flag_beta", "flag_gamma", "flag_delta"],
                "linear_weights": [2.0, 2.5, 2.0, 1.0],
                "quadratic_interactions": [[0, 2, 4.5], [1, 3, -2.0]],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1, 2, 3], "k": 2}],
            },
        },
        {
            "id": "w09_debug_false_positive_skip",
            "split": "dev",
            "domain": "debugging",
            "style": "prose",
            "prompt": (
                "A paging alert fired overnight. We are evaluating four possible explanations: "
                "PatchX, PatchY, ClockSkew, and DiskFull. PatchX and PatchY came from mutually "
                "exclusive deploy branches, so at most one could have been running—and neither "
                "looks likely at all; in fact, evidence argues strongly against both patches "
                "causing the alert. By contrast, logs show strong evidence for ClockSkew and clear "
                "evidence for DiskFull. No paired interactions are suspected. Which factors belong "
                "in the incident report?"
            ),
            "concepts": [
                {"id": "patch_x", "aliases": ["patchx", "patch_x", "_x"]},
                {"id": "patch_y", "aliases": ["patchy", "patch_y", "_y"]},
                {"id": "clock_skew", "aliases": ["clock", "skew"]},
                {"id": "disk_full", "aliases": ["disk", "full"]},
            ],
            "expected_selected": ["clock_skew", "disk_full"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["patch_x", "patch_y"]},
            ],
            "reference_encoding": {
                "variables": ["patch_x", "patch_y", "clock_skew", "disk_full"],
                "linear_weights": [-3.0, -2.0, 4.0, 3.0],
                "quadratic_interactions": [],
                "hard_constraints": [{"type": "mutex", "indices": [0, 1]}],
            },
        },
        {
            "id": "w10_debug_tls_direction",
            "split": "dev",
            "domain": "debugging",
            "style": "prose",
            "prompt": (
                "A TLS handshake failure has four candidate causes: ExpiredCert, WrongSNI, "
                "BrokenProxy, and OldCipher. WrongSNI can only occur when BrokenProxy is present "
                "(BrokenProxy can occur without WrongSNI). WrongSNI carries strong evidence, "
                "BrokenProxy and OldCipher each carry solid evidence, and ExpiredCert carries "
                "only weak evidence. ExpiredCert strongly contradicts OldCipher because they emit "
                "different error codes, while BrokenProxy and OldCipher show slight friction. "
                "BrokenProxy and WrongSNI reinforce each other slightly. Which causes form the "
                "best diagnosis?"
            ),
            "concepts": [
                {"id": "expired_cert", "aliases": ["expired", "cert"]},
                {"id": "wrong_sni", "aliases": ["sni", "wrongsni"]},
                {"id": "broken_proxy", "aliases": ["proxy", "brokenproxy"]},
                {"id": "old_cipher", "aliases": ["cipher", "oldcipher"]},
            ],
            "expected_selected": ["wrong_sni", "broken_proxy", "old_cipher"],
            "expected_constraints": [
                {"type": "requires", "if": "wrong_sni", "then": "broken_proxy"},
            ],
            "reference_encoding": {
                "variables": ["expired_cert", "wrong_sni", "broken_proxy", "old_cipher"],
                "linear_weights": [1.0, 4.0, 2.5, 3.0],
                "quadratic_interactions": [[0, 3, -3.5], [2, 3, -0.5], [1, 2, 1.5]],
                "hard_constraints": [{"type": "requires", "if_index": 1, "then_index": 2}],
            },
        },

        # ==================== DEV: STRATEGY (5 = 4 prose + 1 quant) ====================
        {
            "id": "w11_strat_plg_seo_cap2",
            "split": "dev",
            "domain": "strategy",
            "style": "prose",
            "prompt": (
                "A startup has headcount to pursue strictly two growth channels out of five: SEO, "
                "PaidSearch, FreeTierPLG, EnterpriseSales, and Community. Individually, "
                "FreeTierPLG is strongest, EnterpriseSales and SEO are both solid, PaidSearch is "
                "moderate, and Community is modest. Crucially, SEO and FreeTierPLG create a huge "
                "compounding flywheel together—by far the largest synergy on the board. "
                "EnterpriseSales and Community give a moderate boost together, and SEO plus "
                "Community offer a mild boost. PaidSearch cannibalizes FreeTierPLG and clashes "
                "mildly with EnterpriseSales. Which two channels should the startup pick?"
            ),
            "concepts": [
                {"id": "seo", "aliases": ["seo"]},
                {"id": "paid_search", "aliases": ["paid", "ppc", "sem", "ads"]},
                {"id": "plg", "aliases": ["plg", "free_tier", "freetier"]},
                {"id": "enterprise", "aliases": ["enterprise", "sales"]},
                {"id": "community", "aliases": ["community"]},
            ],
            "expected_selected": ["seo", "plg"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["seo", "paid_search", "plg", "enterprise", "community"], "k": 2},
            ],
            "reference_encoding": {
                "variables": ["seo", "paid_search", "plg", "enterprise", "community"],
                "linear_weights": [2.5, 2.0, 3.5, 2.5, 1.5],
                "quadratic_interactions": [[0, 2, 5.0], [3, 4, 2.0], [0, 4, 1.0], [1, 2, -2.5], [1, 3, -1.0]],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1, 2, 3, 4], "k": 2}],
            },
        },
        {
            "id": "w12_strat_pricing_tiers",
            "split": "dev",
            "domain": "strategy",
            "style": "prose",
            "prompt": (
                "We are finalizing a SaaS pricing model from four levers: FreeTrial, Freemium, "
                "UsageBilling, and AnnualDiscount. FreeTrial and Freemium cannot both be offered "
                "(offering at most one is allowed). AnnualDiscount only applies if Freemium is "
                "active. Freemium looks clearly stronger than FreeTrial on its own; UsageBilling "
                "adds solid standalone revenue and AnnualDiscount adds modest cashflow upside. "
                "Pairing Freemium with UsageBilling creates a massive expansion synergy, while "
                "pairing FreeTrial with UsageBilling creates mild customer confusion. Which levers "
                "should we launch?"
            ),
            "concepts": [
                {"id": "free_trial", "aliases": ["trial", "freetrial"]},
                {"id": "freemium", "aliases": ["freemium"]},
                {"id": "usage_billing", "aliases": ["usage", "metered"]},
                {"id": "annual_discount", "aliases": ["annual", "discount"]},
            ],
            "expected_selected": ["freemium", "usage_billing", "annual_discount"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["free_trial", "freemium"]},
                {"type": "requires", "if": "annual_discount", "then": "freemium"},
            ],
            "reference_encoding": {
                "variables": ["free_trial", "freemium", "usage_billing", "annual_discount"],
                "linear_weights": [1.5, 3.5, 2.5, 1.5],
                "quadratic_interactions": [[1, 2, 4.0], [0, 2, -1.0]],
                "hard_constraints": [
                    {"type": "mutex", "indices": [0, 1]},
                    {"type": "requires", "if_index": 3, "then_index": 1},
                ],
            },
        },
        {
            "id": "w13_strat_launch_regions",
            "split": "dev",
            "domain": "strategy",
            "style": "prose",
            "prompt": (
                "Our expansion team can enter strictly two of four regions this quarter: "
                "NorthAmerica, Europe, APAC, and LATAM. NorthAmerica is our highest-value market, "
                "Europe is our clear second choice, APAC is smaller, and LATAM is smallest. "
                "Entering NorthAmerica and Europe together shares major legal and enterprise "
                "go-to-market synergy. Entering APAC and LATAM together stretches support too "
                "thin and hurts both launches badly. Europe and APAC share minor overlap benefit. "
                "Which two regions should we launch?"
            ),
            "concepts": [
                {"id": "north_america", "aliases": ["north_america", "northamerica", "na", "usa"]},
                {"id": "europe", "aliases": ["europe", "eu", "emea"]},
                {"id": "apac", "aliases": ["apac", "asia"]},
                {"id": "latam", "aliases": ["latam", "latin"]},
            ],
            "expected_selected": ["north_america", "europe"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["north_america", "europe", "apac", "latam"], "k": 2},
            ],
            "reference_encoding": {
                "variables": ["north_america", "europe", "apac", "latam"],
                "linear_weights": [4.5, 3.5, 2.0, 1.5],
                "quadratic_interactions": [[0, 1, 3.0], [2, 3, -3.5], [1, 2, 0.5]],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1, 2, 3], "k": 2}],
            },
        },
        {
            "id": "w14_strat_content_cannibalize",
            "split": "dev",
            "domain": "strategy",
            "style": "prose",
            "prompt": (
                "There is no hard cap on how many marketing programs to run among Webinar, "
                "Podcast, Newsletter, and BlogSEO. Newsletter is our strongest standalone channel, "
                "BlogSEO is strong, and Webinar and Podcast have identical moderate standalone "
                "appeal. However, Podcast and Webinar heavily cannibalize the exact same audience "
                "and hurt net return far more than adding either one helps, whereas BlogSEO and "
                "Newsletter strongly reinforce retention together. Webinar also gives a meaningful "
                "signup boost to Newsletter, giving Webinar a clear edge over Podcast. Which "
                "programs should we fund?"
            ),
            "concepts": [
                {"id": "webinar", "aliases": ["webinar"]},
                {"id": "podcast", "aliases": ["podcast"]},
                {"id": "newsletter", "aliases": ["newsletter"]},
                {"id": "blog_seo", "aliases": ["blog", "seo"]},
            ],
            "expected_selected": ["webinar", "newsletter", "blog_seo"],
            "expected_constraints": [],
            "reference_encoding": {
                "variables": ["webinar", "podcast", "newsletter", "blog_seo"],
                "linear_weights": [2.0, 2.0, 3.5, 3.0],
                "quadratic_interactions": [[0, 1, -4.5], [2, 3, 3.0], [0, 2, 1.5]],
                "hard_constraints": [],
            },
        },
        {
            "id": "w15_strat_hiring_scale_norm",
            "split": "dev",
            "domain": "strategy",
            "style": "quantitative",
            "prompt": (
                "Hire strictly 2 roles from 4 candidates (ROI scores in tens of thousands of "
                "dollars; normalize onto a small scale): BackendEng (+40), DevRel (+20), "
                "StaffInfra (+30), and SalesExec (+35). Pairing BackendEng and StaffInfra gives "
                "+40 delivery synergy. Pairing DevRel and SalesExec gives +10 synergy. Pairing "
                "BackendEng and SalesExec incurs -10 mismatch. Who should you hire?"
            ),
            "concepts": [
                {"id": "backend_eng", "aliases": ["backend"]},
                {"id": "devrel", "aliases": ["devrel", "dev_rel"]},
                {"id": "staff_infra", "aliases": ["infra", "staffinfra"]},
                {"id": "sales_exec", "aliases": ["sales"]},
            ],
            "expected_selected": ["backend_eng", "staff_infra"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["backend_eng", "devrel", "staff_infra", "sales_exec"], "k": 2},
            ],
            "expected_linear_signs": {"backend_eng": "+", "devrel": "+", "staff_infra": "+", "sales_exec": "+"},
            "expected_quad_signs": [["backend_eng", "staff_infra", "+"], ["devrel", "sales_exec", "+"], ["backend_eng", "sales_exec", "-"]],
            "reference_encoding": {
                "variables": ["backend_eng", "devrel", "staff_infra", "sales_exec"],
                "linear_weights": [4.0, 2.0, 3.0, 3.5],
                "quadratic_interactions": [[0, 2, 4.0], [1, 3, 1.0], [0, 3, -1.0]],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1, 2, 3], "k": 2}],
            },
        },

        # ==================== DEV: LOGIC (5 = 3 prose + 2 quant) ====================
        {
            "id": "w16_logic_knapsack_pair",
            "split": "dev",
            "domain": "logic",
            "style": "prose",
            "prompt": (
                "A collector must pick strictly two artifacts from five: ItemOne, ItemTwo, "
                "ItemThree, ItemFour, and ItemFive. ItemTwo and ItemFive cannot be taken together. "
                "Alone, ItemTwo and ItemFive are strong, ItemThree is solid, ItemFour is modest, "
                "and ItemOne is weak. However, pairing ItemThree with ItemFour completes a prized "
                "set and delivers a huge bonus that decisively outweighs ItemTwo paired with "
                "anything else (ItemTwo and ItemThree only share a tiny bonus). Which two items "
                "should be chosen?"
            ),
            "concepts": [
                {"id": "item1", "aliases": ["item1", "item_1", "itemone", "item_one"]},
                {"id": "item2", "aliases": ["item2", "item_2", "itemtwo", "item_two"]},
                {"id": "item3", "aliases": ["item3", "item_3", "itemthree", "item_three"]},
                {"id": "item4", "aliases": ["item4", "item_4", "itemfour", "item_four"]},
                {"id": "item5", "aliases": ["item5", "item_5", "itemfive", "item_five"]},
            ],
            "expected_selected": ["item3", "item4"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["item1", "item2", "item3", "item4", "item5"], "k": 2},
                {"type": "mutex", "concepts": ["item2", "item5"]},
            ],
            "reference_encoding": {
                "variables": ["item1", "item2", "item3", "item4", "item5"],
                "linear_weights": [1.0, 3.0, 2.5, 2.0, 3.0],
                "quadratic_interactions": [[2, 3, 5.0], [1, 2, 0.5]],
                "hard_constraints": [
                    {"type": "exact_k", "indices": [0, 1, 2, 3, 4], "k": 2},
                    {"type": "mutex", "indices": [1, 4]},
                ],
            },
        },
        {
            "id": "w17_logic_independent_set_prose",
            "split": "dev",
            "domain": "logic",
            "style": "prose",
            "prompt": (
                "Five radio towers—Alpha, Beta, Gamma, Delta, and Epsilon—sit in a circle, and "
                "no two neighboring towers may transmit at the same time (neighbors are Alpha "
                "with Beta, Beta with Gamma, Gamma with Delta, Delta with Epsilon, and Epsilon "
                "with Alpha). Turning on Gamma delivers the highest coverage score, Beta and "
                "Epsilon each deliver strong coverage, and Alpha and Delta deliver modest "
                "coverage. There are no extra pair bonuses. Which towers should transmit?"
            ),
            "concepts": [
                {"id": "alpha", "aliases": ["alpha"]},
                {"id": "beta", "aliases": ["beta"]},
                {"id": "gamma", "aliases": ["gamma"]},
                {"id": "delta", "aliases": ["delta"]},
                {"id": "epsilon", "aliases": ["epsilon"]},
            ],
            "expected_selected": ["gamma", "epsilon"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["alpha", "beta"]},
                {"type": "mutex", "concepts": ["beta", "gamma"]},
                {"type": "mutex", "concepts": ["gamma", "delta"]},
                {"type": "mutex", "concepts": ["delta", "epsilon"]},
                {"type": "mutex", "concepts": ["alpha", "epsilon"]},
            ],
            "reference_encoding": {
                "variables": ["alpha", "beta", "gamma", "delta", "epsilon"],
                "linear_weights": [1.5, 2.5, 4.5, 1.5, 3.5],
                "quadratic_interactions": [],
                "hard_constraints": [
                    {"type": "mutex", "indices": [0, 1]},
                    {"type": "mutex", "indices": [1, 2]},
                    {"type": "mutex", "indices": [2, 3]},
                    {"type": "mutex", "indices": [3, 4]},
                    {"type": "mutex", "indices": [0, 4]},
                ],
            },
        },
        {
            "id": "w18_logic_committee_puzzle",
            "split": "dev",
            "domain": "logic",
            "style": "prose",
            "prompt": (
                "Form a committee by choosing strictly two people from Alice, Bob, Carol, and "
                "Dave. If Bob serves, Carol must serve too. Alice and Dave cannot both serve. "
                "Alice is the strongest candidate, Carol is nearly as strong, Bob is weaker, and "
                "Dave is the weakest. In addition, Alice and Carol collaborate famously well "
                "together, adding a strong pairing bonus. Who should serve on the committee?"
            ),
            "concepts": [
                {"id": "alice", "aliases": ["alice"]},
                {"id": "bob", "aliases": ["bob"]},
                {"id": "carol", "aliases": ["carol"]},
                {"id": "dave", "aliases": ["dave"]},
            ],
            "expected_selected": ["alice", "carol"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["alice", "bob", "carol", "dave"], "k": 2},
                {"type": "requires", "if": "bob", "then": "carol"},
                {"type": "mutex", "concepts": ["alice", "dave"]},
            ],
            "reference_encoding": {
                "variables": ["alice", "bob", "carol", "dave"],
                "linear_weights": [3.5, 2.0, 3.0, 1.0],
                "quadratic_interactions": [[0, 2, 2.5]],
                "hard_constraints": [
                    {"type": "exact_k", "indices": [0, 1, 2, 3], "k": 2},
                    {"type": "requires", "if_index": 1, "then_index": 2},
                    {"type": "mutex", "indices": [0, 3]},
                ],
            },
        },
        {
            "id": "w19_logic_maxcut_diamond",
            "split": "dev",
            "domain": "logic",
            "style": "quantitative",
            "prompt": (
                "Solve weighted Max-Cut on 4 vertices (v0, v1, v2, v3) with undirected edge "
                "weights: (v0, v1)=2, (v0, v3)=2, (v1, v2)=2, (v2, v3)=2, and (v1, v3)=1. Break "
                "symmetry by pinning v0 to 1. Maximize the total weight of edges crossing the "
                "cut (x_u + x_v - 2*x_u*x_v per edge)."
            ),
            "concepts": [
                {"id": "v0", "aliases": ["v0"]},
                {"id": "v1", "aliases": ["v1"]},
                {"id": "v2", "aliases": ["v2"]},
                {"id": "v3", "aliases": ["v3"]},
            ],
            "expected_selected": ["v0", "v2"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["v0"], "k": 1},
            ],
            "expected_linear_signs": {"v0": "+", "v1": "+", "v2": "+", "v3": "+"},
            "expected_quad_signs": [["v0", "v1", "-"], ["v0", "v3", "-"], ["v1", "v2", "-"], ["v2", "v3", "-"], ["v1", "v3", "-"]],
            "maxcut_edges": [[0, 1, 2.0], [0, 3, 2.0], [1, 2, 2.0], [2, 3, 2.0], [1, 3, 1.0]],
            "reference_encoding": {
                "variables": ["v0", "v1", "v2", "v3"],
                "linear_weights": [4.0, 5.0, 4.0, 5.0],
                "quadratic_interactions": [[0, 1, -4.0], [0, 3, -4.0], [1, 2, -4.0], [2, 3, -4.0], [1, 3, -2.0]],
                "hard_constraints": [{"type": "exact_k", "indices": [0], "k": 1}],
            },
        },
        {
            "id": "w20_logic_weighted_2sat",
            "split": "dev",
            "domain": "logic",
            "style": "quantitative",
            "prompt": (
                "Maximize the weighted 2-SAT objective over x0, x1, x2: "
                "+2*(x0 OR x1) + 2*(NOT x0 OR x2) + 2*(NOT x1 OR NOT x2) + 2*x0. "
                "Use (x0 OR x1) = x0 + x1 - x0*x1, (NOT x0 OR x2) = 1 - x0 + x0*x2, "
                "and (NOT x1 OR NOT x2) = 1 - x1*x2. Which variables should be true?"
            ),
            "concepts": [
                {"id": "x0", "aliases": ["x0"]},
                {"id": "x1", "aliases": ["x1"]},
                {"id": "x2", "aliases": ["x2"]},
            ],
            "expected_selected": ["x0", "x2"],
            "expected_constraints": [],
            "expected_linear_signs": {"x0": "+", "x1": "+", "x2": "0"},
            "expected_quad_signs": [["x0", "x1", "-"], ["x0", "x2", "+"], ["x1", "x2", "-"]],
            "reference_encoding": {
                "variables": ["x0", "x1", "x2"],
                "linear_weights": [2.0, 2.0, 0.0],
                "quadratic_interactions": [[0, 1, -2.0], [0, 2, 2.0], [1, 2, -2.0]],
                "hard_constraints": [],
            },
        },

        # ==================== HELD-OUT: ARCHITECTURE (3 = 3 prose) ====================
        {
            "id": "w21_ho_arch_auth_obs",
            "split": "heldout",
            "domain": "architecture",
            "style": "prose",
            "prompt": (
                "Pick modules for an API platform across security and monitoring: OAuthTwo, "
                "ApiKeys, OpenTelemetry, Prometheus, and Grafana. OAuthTwo and ApiKeys cannot "
                "both be enabled (allowing neither is technically valid). Grafana depends on "
                "Prometheus being installed. OAuthTwo is clearly preferred over ApiKeys, "
                "OpenTelemetry is very valuable, and Prometheus and Grafana each carry solid "
                "standalone appeal. Prometheus and Grafana deliver an extraordinary dashboarding "
                "payoff together, OpenTelemetry works strongly with Prometheus, and OAuthTwo "
                "gives a small audit bonus with OpenTelemetry. Which modules should we enable?"
            ),
            "concepts": [
                {"id": "oauth2", "aliases": ["oauth", "oauth2", "oauthtwo", "oauth_two"]},
                {"id": "api_keys", "aliases": ["apikey", "api_key", "api_keys", "apikeys"]},
                {"id": "opentelemetry", "aliases": ["opentelemetry", "otel"]},
                {"id": "prometheus", "aliases": ["prometheus", "prom"]},
                {"id": "grafana", "aliases": ["grafana"]},
            ],
            "expected_selected": ["oauth2", "opentelemetry", "prometheus", "grafana"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["oauth2", "api_keys"]},
                {"type": "requires", "if": "grafana", "then": "prometheus"},
            ],
            "reference_encoding": {
                "variables": ["oauth2", "api_keys", "opentelemetry", "prometheus", "grafana"],
                "linear_weights": [3.5, 1.5, 3.0, 2.0, 2.0],
                "quadratic_interactions": [[3, 4, 4.0], [2, 3, 2.5], [0, 2, 1.0]],
                "hard_constraints": [
                    {"type": "mutex", "indices": [0, 1]},
                    {"type": "requires", "if_index": 4, "then_index": 3},
                ],
            },
        },
        {
            "id": "w22_ho_arch_two_warehouses",
            "split": "heldout",
            "domain": "architecture",
            "style": "prose",
            "prompt": (
                "An analytics team must choose strictly two data engines out of four: ClickHouse, "
                "Snowflake, BigQuery, and DuckDB. ClickHouse is the strongest single engine, "
                "Snowflake and BigQuery are solid runners-up, and DuckDB is smaller on its own. "
                "However, ClickHouse and DuckDB pair brilliantly for local-dev-to-cluster parity, "
                "adding a massive synergy. Snowflake and BigQuery duplicate each other badly and "
                "carry a severe penalty together, while ClickHouse and Snowflake create mild "
                "friction. Which two engines belong in the architecture?"
            ),
            "concepts": [
                {"id": "clickhouse", "aliases": ["clickhouse", "click_house"]},
                {"id": "snowflake", "aliases": ["snowflake"]},
                {"id": "bigquery", "aliases": ["bigquery", "big_query", "bq"]},
                {"id": "duckdb", "aliases": ["duckdb", "duck_db"]},
            ],
            "expected_selected": ["clickhouse", "duckdb"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["clickhouse", "snowflake", "bigquery", "duckdb"], "k": 2},
            ],
            "reference_encoding": {
                "variables": ["clickhouse", "snowflake", "bigquery", "duckdb"],
                "linear_weights": [4.0, 2.5, 2.5, 2.0],
                "quadratic_interactions": [[0, 3, 4.5], [1, 2, -4.0], [0, 1, -1.0]],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1, 2, 3], "k": 2}],
            },
        },
        {
            "id": "w23_ho_arch_graphql_addon",
            "split": "heldout",
            "domain": "architecture",
            "style": "prose",
            "prompt": (
                "We are weighing four optional API gateway upgrades: GraphQLGateway, EdgeCaching, "
                "DataLoader, and SchemaRegistry. DataLoader only works if GraphQLGateway is "
                "adopted. On their own, GraphQLGateway and DataLoader carry real maintenance "
                "costs (DataLoader slightly more), whereas EdgeCaching has strong standalone "
                "benefit and SchemaRegistry has modest benefit. Turning on GraphQLGateway and "
                "DataLoader together unlocks a massive batching payoff that far exceeds both "
                "costs combined; SchemaRegistry also pairs strongly with GraphQLGateway. "
                "EdgeCaching suffers only slight friction with GraphQLGateway. Which upgrades "
                "should we adopt?"
            ),
            "concepts": [
                {"id": "graphql_gateway", "aliases": ["graphql", "gateway"]},
                {"id": "edge_caching", "aliases": ["edge", "caching", "cache"]},
                {"id": "dataloader", "aliases": ["dataloader", "data_loader", "loader"]},
                {"id": "schema_registry", "aliases": ["schema", "registry"]},
            ],
            "expected_selected": ["graphql_gateway", "edge_caching", "dataloader", "schema_registry"],
            "expected_constraints": [
                {"type": "requires", "if": "dataloader", "then": "graphql_gateway"},
            ],
            "reference_encoding": {
                "variables": ["graphql_gateway", "edge_caching", "dataloader", "schema_registry"],
                "linear_weights": [-1.0, 3.5, -1.5, 1.5],
                "quadratic_interactions": [[0, 2, 5.0], [0, 3, 2.5], [0, 1, -0.5]],
                "hard_constraints": [{"type": "requires", "if_index": 2, "then_index": 0}],
            },
        },

        # ==================== HELD-OUT: DEBUGGING (2 = 2 prose) ====================
        {
            "id": "w24_ho_debug_deadlock_locks",
            "split": "heldout",
            "domain": "debugging",
            "style": "prose",
            "prompt": (
                "A database deadlock involves five possible culprits: LockOrders, LockInventory, "
                "LockBilling, WorkerPool, and CronSync. CronSync can only run when WorkerPool is "
                "active. LockBilling and CronSync cannot both be active in the same incident path "
                "(at most one). Individually, WorkerPool looks quite unlikely, LockOrders, "
                "LockInventory, and CronSync each have slight suspicion, and LockBilling has "
                "moderate suspicion. Crucially, LockOrders and LockInventory together explain the "
                "lock cycle powerfully, and WorkerPool plus CronSync also strongly corroborate "
                "each other—easily outweighing LockBilling. Which set best explains the deadlock?"
            ),
            "concepts": [
                {"id": "lock_orders", "aliases": ["orders", "lockorders"]},
                {"id": "lock_inventory", "aliases": ["inventory", "lockinventory"]},
                {"id": "lock_billing", "aliases": ["billing", "lockbilling"]},
                {"id": "worker_pool", "aliases": ["worker", "workerpool"]},
                {"id": "cron_sync", "aliases": ["cron", "cronsync"]},
            ],
            "expected_selected": ["lock_orders", "lock_inventory", "worker_pool", "cron_sync"],
            "expected_constraints": [
                {"type": "requires", "if": "cron_sync", "then": "worker_pool"},
                {"type": "mutex", "concepts": ["lock_billing", "cron_sync"]},
            ],
            "reference_encoding": {
                "variables": ["lock_orders", "lock_inventory", "lock_billing", "worker_pool", "cron_sync"],
                "linear_weights": [1.0, 1.0, 1.5, -1.0, 1.5],
                "quadratic_interactions": [[0, 1, 5.0], [3, 4, 4.5]],
                "hard_constraints": [
                    {"type": "requires", "if_index": 4, "then_index": 3},
                    {"type": "mutex", "indices": [2, 4]},
                ],
            },
        },
        {
            "id": "w25_ho_debug_mitigate_pair",
            "split": "heldout",
            "domain": "debugging",
            "style": "prose",
            "prompt": (
                "During an active API overload, on-call may deploy strictly two emergency "
                "mitigations from five: RateLimit, CircuitBreaker, DisableExports, IncreaseTimeout, "
                "and AddReplicas. RateLimit and AddReplicas are each strong alone, CircuitBreaker "
                "and DisableExports are moderate, and IncreaseTimeout is weak. RateLimit and "
                "CircuitBreaker powerfully reinforce each other when deployed together, making "
                "them the clear winning pair; IncreaseTimeout and AddReplicas backfire badly "
                "together by piling up queues, and RateLimit plus DisableExports offer only a "
                "tiny extra gain. Which two mitigations should be applied?"
            ),
            "concepts": [
                {"id": "rate_limit", "aliases": ["rate", "ratelimit", "throttle"]},
                {"id": "circuit_breaker", "aliases": ["circuit", "breaker"]},
                {"id": "disable_exports", "aliases": ["export", "disable_export"]},
                {"id": "increase_timeout", "aliases": ["timeout"]},
                {"id": "add_replicas", "aliases": ["replica", "scale"]},
            ],
            "expected_selected": ["rate_limit", "circuit_breaker"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["rate_limit", "circuit_breaker", "disable_exports", "increase_timeout", "add_replicas"], "k": 2},
            ],
            "reference_encoding": {
                "variables": ["rate_limit", "circuit_breaker", "disable_exports", "increase_timeout", "add_replicas"],
                "linear_weights": [3.5, 2.5, 1.5, 1.0, 2.5],
                "quadratic_interactions": [[0, 1, 4.5], [3, 4, -3.5], [0, 2, 0.5]],
                "hard_constraints": [{"type": "exact_k", "indices": [0, 1, 2, 3, 4], "k": 2}],
            },
        },

        # ==================== HELD-OUT: STRATEGY (3 = 2 prose + 1 quant) ====================
        {
            "id": "w26_ho_strat_roadmap_pick3",
            "split": "heldout",
            "domain": "strategy",
            "style": "prose",
            "prompt": (
                "Your product squad can ship strictly three of six roadmap items next quarter: "
                "SSO, AuditLogs, PublicAPI, Webhooks, MobileApp, and DarkMode. AuditLogs only "
                "works if SSO ships too. MobileApp and PublicAPI are strong standalone bets, SSO "
                "and Webhooks are solid, AuditLogs is modest, and DarkMode is minor. PublicAPI "
                "and Webhooks unlock a huge developer-ecosystem payoff together, and SSO plus "
                "AuditLogs unlock a strong enterprise payoff—while MobileApp conflicts heavily "
                "with PublicAPI over shared backend engineers. Which three features should ship?"
            ),
            "concepts": [
                {"id": "sso", "aliases": ["sso"]},
                {"id": "audit_logs", "aliases": ["audit", "auditlog"]},
                {"id": "public_api", "aliases": ["api", "publicapi"]},
                {"id": "webhooks", "aliases": ["webhook"]},
                {"id": "mobile_app", "aliases": ["mobile"]},
                {"id": "dark_mode", "aliases": ["dark"]},
            ],
            "expected_selected": ["sso", "public_api", "webhooks"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["sso", "audit_logs", "public_api", "webhooks", "mobile_app", "dark_mode"], "k": 3},
                {"type": "requires", "if": "audit_logs", "then": "sso"},
            ],
            "reference_encoding": {
                "variables": ["sso", "audit_logs", "public_api", "webhooks", "mobile_app", "dark_mode"],
                "linear_weights": [2.5, 1.0, 3.5, 2.5, 2.5, 0.5],
                "quadratic_interactions": [[2, 3, 4.5], [0, 1, 2.5], [2, 4, -3.5]],
                "hard_constraints": [
                    {"type": "exact_k", "indices": [0, 1, 2, 3, 4, 5], "k": 3},
                    {"type": "requires", "if_index": 1, "then_index": 0},
                ],
            },
        },
        {
            "id": "w27_ho_strat_copilot_bundle",
            "split": "heldout",
            "domain": "strategy",
            "style": "prose",
            "prompt": (
                "Decide which AI product bets to launch among CodeCopilot, DocAssistant, "
                "EvalSuite, PromptCache, and OnPremLLM. EvalSuite only makes sense alongside "
                "CodeCopilot, and OnPremLLM depends on EvalSuite. CodeCopilot is a blockbuster "
                "standalone bet, DocAssistant and PromptCache each bring clear positive value, "
                "EvalSuite costs modest engineering effort on its own, and OnPremLLM is very "
                "expensive to build and support with no compensating synergy. However, EvalSuite "
                "massively boosts CodeCopilot quality, PromptCache boosts CodeCopilot strongly, "
                "and PromptCache gives DocAssistant a small lift. Which bets should launch?"
            ),
            "concepts": [
                {"id": "code_copilot", "aliases": ["copilot", "code"]},
                {"id": "doc_assistant", "aliases": ["doc", "assistant"]},
                {"id": "eval_suite", "aliases": ["eval", "suite"]},
                {"id": "prompt_cache", "aliases": ["cache", "prompt"]},
                {"id": "on_prem_llm", "aliases": ["onprem", "on_prem", "llm"]},
            ],
            "expected_selected": ["code_copilot", "doc_assistant", "eval_suite", "prompt_cache"],
            "expected_constraints": [
                {"type": "requires", "if": "eval_suite", "then": "code_copilot"},
                {"type": "requires", "if": "on_prem_llm", "then": "eval_suite"},
            ],
            "reference_encoding": {
                "variables": ["code_copilot", "doc_assistant", "eval_suite", "prompt_cache", "on_prem_llm"],
                "linear_weights": [4.0, 2.5, -1.0, 2.0, -3.5],
                "quadratic_interactions": [[0, 2, 4.0], [0, 3, 2.5], [1, 3, 1.0]],
                "hard_constraints": [
                    {"type": "requires", "if_index": 2, "then_index": 0},
                    {"type": "requires", "if_index": 4, "then_index": 2},
                ],
            },
        },
        {
            "id": "w28_ho_strat_partner_bundle",
            "split": "heldout",
            "domain": "strategy",
            "style": "quantitative",
            "prompt": (
                "Evaluate GTM deals: PartnerAWS (+4), PartnerGCP (+2), MarketplaceListing (+2.5), "
                "and CoMarketing (+1.5). Exclusivity allows at most one of PartnerAWS or "
                "PartnerGCP. CoMarketing adds +2 synergy with PartnerGCP and +1 with PartnerAWS. "
                "MarketplaceListing adds +4 synergy with PartnerAWS and +1 with PartnerGCP. "
                "Which deal bundle maximizes value?"
            ),
            "concepts": [
                {"id": "partner_aws", "aliases": ["aws"]},
                {"id": "partner_gcp", "aliases": ["gcp"]},
                {"id": "marketplace", "aliases": ["marketplace", "listing"]},
                {"id": "co_marketing", "aliases": ["comarketing", "co_marketing", "marketing"]},
            ],
            "expected_selected": ["partner_aws", "marketplace", "co_marketing"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["partner_aws", "partner_gcp"]},
            ],
            "expected_linear_signs": {"partner_aws": "+", "partner_gcp": "+", "marketplace": "+", "co_marketing": "+"},
            "expected_quad_signs": [["co_marketing", "partner_gcp", "+"], ["co_marketing", "partner_aws", "+"], ["marketplace", "partner_aws", "+"]],
            "reference_encoding": {
                "variables": ["partner_aws", "partner_gcp", "marketplace", "co_marketing"],
                "linear_weights": [4.0, 2.0, 2.5, 1.5],
                "quadratic_interactions": [[1, 3, 2.0], [0, 3, 1.0], [0, 2, 4.0], [1, 2, 1.0]],
                "hard_constraints": [{"type": "mutex", "indices": [0, 1]}],
            },
        },

        # ==================== HELD-OUT: LOGIC (2 = 1 prose + 1 quant) ====================
        {
            "id": "w29_ho_logic_exam_schedule",
            "split": "heldout",
            "domain": "logic",
            "style": "prose",
            "prompt": (
                "Plan a study schedule choosing among five modules: Algebra, Biology, Chemistry, "
                "Design, and Ethics. You may take at most one of Algebra or Biology (skipping "
                "both is permitted). You must take strictly one of Chemistry or Design. Ethics "
                "can only be taken if Design is also taken. Biology is clearly stronger than "
                "Algebra alone, Design and Ethics are solid choices, and Chemistry is slightly "
                "stronger than Design alone. Crucially, Biology and Design reinforce each other "
                "strongly, decisively beating Algebra paired with Chemistry. Chemistry also adds "
                "a tiny bonus with Ethics that cannot offset dropping Design. Which modules should "
                "be chosen?"
            ),
            "concepts": [
                {"id": "algebra", "aliases": ["algebra"]},
                {"id": "biology", "aliases": ["biology"]},
                {"id": "chemistry", "aliases": ["chemistry"]},
                {"id": "design", "aliases": ["design"]},
                {"id": "ethics", "aliases": ["ethics"]},
            ],
            "expected_selected": ["biology", "design", "ethics"],
            "expected_constraints": [
                {"type": "mutex", "concepts": ["algebra", "biology"]},
                {"type": "exact_k", "concepts": ["chemistry", "design"], "k": 1},
                {"type": "requires", "if": "ethics", "then": "design"},
            ],
            "reference_encoding": {
                "variables": ["algebra", "biology", "chemistry", "design", "ethics"],
                "linear_weights": [1.5, 3.5, 2.0, 1.5, 2.5],
                "quadratic_interactions": [[1, 3, 4.0], [0, 2, 1.5], [2, 4, 0.5]],
                "hard_constraints": [
                    {"type": "mutex", "indices": [0, 1]},
                    {"type": "exact_k", "indices": [2, 3], "k": 1},
                    {"type": "requires", "if_index": 4, "then_index": 3},
                ],
            },
        },
        {
            "id": "w30_ho_logic_maxcut_triangle_tail",
            "split": "heldout",
            "domain": "logic",
            "style": "quantitative",
            "prompt": (
                "Solve weighted Max-Cut on 4 vertices (NodeA, NodeB, NodeC, NodeD) with undirected "
                "edges: (NodeA, NodeB)=3, (NodeB, NodeC)=2, (NodeA, NodeC)=1, and (NodeC, NodeD)=3. "
                "Pin NodeA to 1 to break symmetry. Maximize total weight of edges crossing the cut "
                "(x_u + x_v - 2*x_u*x_v per edge)."
            ),
            "concepts": [
                {"id": "node_a", "aliases": ["nodea", "node_a"]},
                {"id": "node_b", "aliases": ["nodeb", "node_b"]},
                {"id": "node_c", "aliases": ["nodec", "node_c"]},
                {"id": "node_d", "aliases": ["noded", "node_d"]},
            ],
            "expected_selected": ["node_a", "node_c"],
            "expected_constraints": [
                {"type": "exact_k", "concepts": ["node_a"], "k": 1},
            ],
            "expected_linear_signs": {"node_a": "+", "node_b": "+", "node_c": "+", "node_d": "+"},
            "expected_quad_signs": [["node_a", "node_b", "-"], ["node_b", "node_c", "-"], ["node_a", "node_c", "-"], ["node_c", "node_d", "-"]],
            "maxcut_edges": [[0, 1, 3.0], [1, 2, 2.0], [0, 2, 1.0], [2, 3, 3.0]],
            "reference_encoding": {
                "variables": ["node_a", "node_b", "node_c", "node_d"],
                "linear_weights": [4.0, 5.0, 6.0, 3.0],
                "quadratic_interactions": [[0, 1, -6.0], [1, 2, -4.0], [0, 2, -2.0], [2, 3, -6.0]],
                "hard_constraints": [{"type": "exact_k", "indices": [0], "k": 1}],
            },
        },
    ]

    assert len(problems) == 30
    dev = [p for p in problems if p["split"] == "dev"]
    heldout = [p for p in problems if p["split"] == "heldout"]
    prose = [p for p in problems if p["style"] == "prose"]
    assert len(dev) == 20, len(dev)
    assert len(heldout) == 10, len(heldout)
    assert len(prose) >= 20, len(prose)

    for prob in problems:
        verify_problem(prob)
        print(
            f"OK [{prob['split']:7s}|{prob['style']:12s}] {prob['id']:33s} "
            f"opt={prob['expected_selected']} margin25%={prob['worst_case_25pct_margin']:+.3f} "
            f"(vs {prob['closest_runner_up']})"
        )

    dev_path = ROOT / "bench" / "word_problems_dev.json"
    ho_path = ROOT / "bench" / "word_problems_heldout.json"
    all_path = ROOT / "bench" / "word_problems.json"
    dev_path.write_text(json.dumps(dev, indent=2) + "\n")
    ho_path.write_text(json.dumps(heldout, indent=2) + "\n")
    all_path.write_text(json.dumps(problems, indent=2) + "\n")
    print(f"\nWrote {len(dev)} dev + {len(heldout)} held-out ({len(prose)} plain prose, {30 - len(prose)} quantitative).")


if __name__ == "__main__":
    main()
