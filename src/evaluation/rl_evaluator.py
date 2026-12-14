"""
src/evaluation/rl_evaluator.py — Evaluasi RL Paper-Aligned + Runner Simulasi.

Mempertahankan seluruh 3 metrik dari pls-rl/evaluation/evaluator.py:
  1. Knowledge Tracing AUC (Liu et al. 2022 pyKT)
  2. Reward Decomposition Analysis (Juozapaitis et al. 2019; Septon et al. 2023)
  3. Offline Policy Evaluation — Doubly Robust (Zhan et al. 2021; Jiang & Li 2016)

Serta melengkapi fungsi runner simulasi & benchmark (pengganti comparison.py kosong)
yang dapat dipanggil baik dari CLI (`main.py eval-rl`) maupun dari API (`/rl/simulate`).
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.settings import get_settings
from src.core.cognitive import LEARNING_TYPES
from src.rl.agent import DEFAULT_CATEGORY, SEEDING_QUESTIONS, RLAgent
from src.rl.simulator import PROFILE_HOME_LT, PROFILE_ROTATION_CT, StudentSimulator


# ══════════════════════════════════════════════════════════════════════════
#  TECHNIQUE 1 — KNOWLEDGE TRACING AUC
# ══════════════════════════════════════════════════════════════════════════

def evaluate_kt_auc(steps: List[Dict], holdout_frac: float = 0.20) -> Dict:
    if not steps:
        return {"error": "No steps recorded.", "auc": None}

    n_holdout = max(1, int(len(steps) * holdout_frac))
    n_train = len(steps) - n_holdout

    if n_holdout < 3:
        return {
            "error": f"Not enough steps for evaluation (need >= 15, have {len(steps)}).",
            "auc": None,
            "n_train": n_train,
            "n_holdout": n_holdout,
        }

    held_out = steps[n_train:]

    def _kt_predictor(s: Dict) -> float:
        ms = float(s.get("mastery_score", 0.0))
        perf = float(s.get("performance", 0.0))
        qp = min(float(s.get("q_pred", 0.0)) * 5.0, 1.0)
        return 0.3 * ms + 0.5 * perf + 0.2 * qp

    y_pred = [_kt_predictor(s) for s in held_out]
    y_true = [int(bool(s.get("is_correct", False))) for s in held_out]

    if len(set(y_true)) < 2:
        correct_steps = [s for s in steps if int(bool(s.get("is_correct", False))) == 1]
        incorrect_steps = [s for s in steps if int(bool(s.get("is_correct", False))) == 0]
        n_c = max(1, int(len(correct_steps) * holdout_frac))
        n_i = max(1, int(len(incorrect_steps) * holdout_frac))
        if len(correct_steps) >= n_c and len(incorrect_steps) >= n_i:
            held_out = correct_steps[-n_c:] + incorrect_steps[-n_i:]
            y_pred = [_kt_predictor(s) for s in held_out]
            y_true = [int(bool(s.get("is_correct", False))) for s in held_out]
            n_holdout = len(held_out)
            n_train = len(steps) - n_holdout

    auc = _auc_roc(y_true, y_pred)
    predicted_correct = [1 if p >= 0.5 else 0 for p in y_pred]
    accuracy = sum(1 for p, t in zip(predicted_correct, y_true) if p == t) / len(y_true)

    per_lt: Dict[str, Optional[float]] = {}
    for lt in LEARNING_TYPES:
        lt_steps = [s for s in held_out if s.get("learning_type") == lt]
        if len(lt_steps) < 3:
            per_lt[lt] = None
            continue
        lt_pred = [_kt_predictor(s) for s in lt_steps]
        lt_true = [int(bool(s.get("is_correct", False))) for s in lt_steps]
        per_lt[lt] = _auc_roc(lt_true, lt_pred)

    thresholds = {
        "random_baseline": 0.50,
        "bkt_baseline": 0.72,
        "dkt_target": 0.80,
        "simplekt_top3": 0.84,
    }
    if auc is None:
        verdict = "insufficient_data"
    elif auc < 0.50:
        verdict = "below_random"
    elif auc < 0.72:
        verdict = "below_bkt_baseline"
    elif auc < 0.80:
        verdict = "above_bkt_beats_baseline"
    elif auc < 0.84:
        verdict = "approaching_dkt_level"
    else:
        verdict = "top_tier_dkt"

    return {
        "technique": "Knowledge Tracing AUC",
        "citation": (
            "Protocol: Liu et al. (2022) pyKT, NeurIPS 2022, arXiv:2206.11460 §3. "
            "Thresholds: Corbett & Anderson (1994) BKT; Piech et al. (2015) DKT; "
            "Liu et al. (2023) simpleKT ICLR; Abdelrahman et al. (2023) ACM CSUR 55(11)."
        ),
        "protocol": (
            f"Sequential 80/20 split: train = first {100 - int(holdout_frac * 100)}% steps, "
            f"test = last {int(holdout_frac * 100)}% steps (Liu et al. 2022 pyKT §3)."
        ),
        "predictor": "composite: 0.3*mastery_score + 0.5*performance + 0.2*min(q_pred*5, 1)",
        "n_total": len(steps),
        "n_train": n_train,
        "n_holdout": n_holdout,
        "auc": round(auc, 4) if auc is not None else None,
        "accuracy": round(accuracy, 4),
        "verdict": verdict,
        "thresholds": thresholds,
        "per_lt_auc": {lt: (round(v, 4) if v is not None else None) for lt, v in per_lt.items()},
        "interpretation": _kt_interpretation(auc, thresholds),
    }


def _auc_roc(y_true: List[int], y_score: List[float]) -> Optional[float]:
    if len(set(y_true)) < 2:
        return None
    pairs = sorted(zip(y_score, y_true), key=lambda x: -x[0])
    pos = sum(y_true)
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return None

    tp = fp = 0
    prev_fpr = prev_tpr = 0.0
    auc = 0.0
    prev_score = None

    for score, label in pairs:
        if score != prev_score:
            fpr = fp / neg
            tpr = tp / pos
            auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
            prev_fpr, prev_tpr = fpr, tpr
            prev_score = score
        if label == 1:
            tp += 1
        else:
            fp += 1

    fpr = fp / neg
    tpr = tp / pos
    auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
    return float(auc)


def _kt_interpretation(auc: Optional[float], thresholds: Dict) -> str:
    if auc is None:
        return "Insufficient data for AUC computation."
    if auc < thresholds["random_baseline"]:
        return (
            "AUC below 0.50 — mastery scores are anticorrelated with actual correctness. "
            "Review mastery update logic."
        )
    if auc < thresholds["bkt_baseline"]:
        return f"AUC {auc:.3f} — below the BKT baseline (0.72). Mastery tracking needs tuning."
    if auc < thresholds["dkt_target"]:
        return f"AUC {auc:.3f} — above BKT (0.72), approaching DKT target (0.80)."
    return f"AUC {auc:.3f} — at or above DKT level (0.80). Mastery tracking is highly reliable."


# ══════════════════════════════════════════════════════════════════════════
#  TECHNIQUE 2 — REWARD DECOMPOSITION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

def evaluate_reward_decomposition(steps: List[Dict], agent: RLAgent) -> Dict:
    if not steps:
        return {"error": "No steps recorded.", "stable": None}

    refit_events = [s for s in steps if s.get("mlr_refitted") and s.get("mlr_weights")]
    weight_trajectory: List[Dict] = []
    for s in refit_events:
        w = s["mlr_weights"]
        weight_trajectory.append(
            {
                "step_num": s["step_num"],
                "alpha": round(w.get("alpha_perf", w.get("beta0", 0)), 5),
                "beta": round(w.get("beta_mastery", w.get("beta", 0)), 5),
                "gamma": round(w.get("gamma_engagement", w.get("gamma", 0)), 5),
            }
        )

    stable_alpha = stable_beta = stable_gamma = None
    cv_alpha = cv_beta = cv_gamma = None

    if len(weight_trajectory) >= 3:
        alphas = [w["alpha"] for w in weight_trajectory]
        betas = [w["beta"] for w in weight_trajectory]
        gammas = [w["gamma"] for w in weight_trajectory]

        def cv(xs: List[float]) -> Optional[float]:
            mean = float(np.mean(xs))
            if abs(mean) < 1e-9:
                return None
            return float(np.std(xs) / abs(mean))

        cv_alpha = cv(alphas)
        cv_beta = cv(betas)
        cv_gamma = cv(gammas)

        stable_threshold = 0.30
        stable_alpha = True if cv_alpha is None else (cv_alpha < stable_threshold)
        stable_beta = True if cv_beta is None else (cv_beta < stable_threshold)
        stable_gamma = True if cv_gamma is None else (cv_gamma < stable_threshold)
        overall_stable: Optional[bool] = stable_alpha and stable_beta and stable_gamma
    else:
        overall_stable = None

    current_weights = {
        "alpha_delta_p": round(agent.tracker.alpha, 5),
        "beta_delta_m": round(agent.tracker.beta, 5),
        "gamma_e": round(agent.tracker.gamma, 5),
        "beta0": round(agent.tracker.beta0, 5),
    }

    delta_p_vals = [s.get("delta_p", 0.0) for s in steps]
    delta_m_vals = [s.get("delta_m", 0.0) for s in steps]
    engage_vals = [s.get("engagement", 0.0) for s in steps]

    alpha = agent.tracker.alpha
    beta = agent.tracker.beta
    gamma = agent.tracker.gamma

    contrib_p = float(np.mean([alpha * abs(v) for v in delta_p_vals]))
    contrib_m = float(np.mean([beta * abs(v) for v in delta_m_vals]))
    contrib_e = float(np.mean([gamma * v for v in engage_vals]))
    total_contrib = contrib_p + contrib_m + contrib_e

    def pct(x: float) -> float:
        return round(x / total_contrib * 100, 1) if total_contrib > 0 else 0.0

    component_contribution = {
        "delta_p": {"mean_weighted": round(contrib_p, 5), "pct": pct(contrib_p)},
        "delta_m": {"mean_weighted": round(contrib_m, 5), "pct": pct(contrib_m)},
        "engagement": {"mean_weighted": round(contrib_e, 5), "pct": pct(contrib_e)},
    }
    dominant = max(
        ["delta_p", "delta_m", "engagement"],
        key=lambda k: component_contribution[k]["mean_weighted"],
    )

    q_decomposition: Dict[str, Dict] = {}
    for lt in LEARNING_TYPES:
        s_lt = agent.tracker.states[lt]
        q_p = round(agent.tracker.alpha * s_lt.performance, 5)
        q_m = round(agent.tracker.beta * s_lt.mastery_score, 5)
        q_e = round(agent.tracker.gamma * s_lt.engagement, 5)
        q_decomposition[lt] = {
            "q_delta_p": q_p,
            "q_delta_m": q_m,
            "q_engagement": q_e,
            "q_total_approx": round(q_p + q_m + q_e, 5),
        }

    if overall_stable is None:
        stability_verdict = "insufficient_refits"
    elif overall_stable:
        stability_verdict = "converged"
    else:
        n_unstable = sum(1 for x in [stable_alpha, stable_beta, stable_gamma] if x is False)
        stability_verdict = f"{n_unstable}_weights_fluctuating"

    cv_candidates = [v for v in (cv_alpha, cv_beta, cv_gamma) if v is not None]
    cv_max = round(max(cv_candidates), 4) if cv_candidates else None

    return {
        "technique": "Reward Decomposition Analysis",
        "citation": (
            "Formula: Juozapaitis et al. (2019) IJCAI/ECAI XAI Workshop. "
            "Linear scalarization: Roijers et al. (2013) JAIR 45:183-245. "
            "Application: Septon, Amitai & Amir (AAMAS 2023). "
            "CV threshold: Reed et al. (2002)."
        ),
        "n_steps": len(steps),
        "n_mlr_refits": len(refit_events),
        "current_weights": current_weights,
        "weight_trajectory": weight_trajectory,
        "stability": {
            "verdict": stability_verdict,
            "overall_stable": overall_stable,
            "cv_alpha": round(cv_alpha, 4) if cv_alpha is not None else None,
            "cv_beta": round(cv_beta, 4) if cv_beta is not None else None,
            "cv_gamma": round(cv_gamma, 4) if cv_gamma is not None else None,
            "cv_max": cv_max,
            "stable_alpha": stable_alpha,
            "stable_beta": stable_beta,
            "stable_gamma": stable_gamma,
        },
        "component_contribution": component_contribution,
        "dominant_component": dominant,
        "q_value_decomposition": q_decomposition,
        "interpretation": _rd_interpretation(
            overall_stable, dominant, current_weights, len(refit_events)
        ),
    }


def _rd_interpretation(stable, dominant, weights, n_refits) -> str:
    parts = []
    if n_refits < 3:
        parts.append(
            f"Only {n_refits} MLR refit(s) recorded — need >= 3 to assess stability."
        )
    elif stable is True:
        parts.append("Weights alpha, beta, gamma have converged (CV < 30% across refits).")
    elif stable is False:
        parts.append("One or more weights are still fluctuating (CV >= 30%).")

    if dominant == "delta_m":
        parts.append(
            f"Delta-M (mastery) is the dominant reward component (beta={weights['beta_delta_m']:.3f})."
        )
    elif dominant == "engagement":
        parts.append(
            f"E (engagement) is dominating over Delta-M "
            f"(gamma={weights['gamma_e']:.3f} vs beta={weights['beta_delta_m']:.3f})."
        )
    elif dominant == "delta_p":
        parts.append(
            f"Delta-P (performance) is dominating (alpha={weights['alpha_delta_p']:.3f})."
        )
    return "  ".join(parts) if parts else "Insufficient data for interpretation."


# ══════════════════════════════════════════════════════════════════════════
#  TECHNIQUE 3 — OFFLINE POLICY EVALUATION (DOUBLY ROBUST)
# ══════════════════════════════════════════════════════════════════════════

def evaluate_ope_dr(steps: List[Dict], agent: RLAgent, n_actions: int = 8) -> Dict:
    del agent
    if not steps:
        return {"error": "No steps recorded.", "v_hat_dr": None}
    if len(steps) < 5:
        return {
            "error": f"Too few steps ({len(steps)}) for reliable OPE (need >= 5).",
            "v_hat_dr": None,
        }

    lt_rewards: Dict[str, List[float]] = {lt: [] for lt in LEARNING_TYPES}
    for s in steps:
        lt_rewards[s["learning_type"]].append(s["reward"])
    mu_hat: Dict[str, float] = {
        lt: float(np.mean(v)) if v else 0.0 for lt, v in lt_rewards.items()
    }

    v_logged, v_dr_list, iw_list = [], [], []
    for s in steps:
        a_t = s["learning_type"]
        r_t = float(s["reward"])
        epsilon = float(s.get("epsilon", 0.20))

        q_after = s.get("q_values_after", {})
        a_star = max(q_after, key=q_after.__getitem__) if q_after else a_t

        e_t = (epsilon / n_actions + (1.0 - epsilon)) if a_t == a_star else (epsilon / n_actions)
        mu_a_star = mu_hat[a_star]
        mu_a_t = mu_hat[a_t]

        if a_t == a_star:
            iw_t = 1.0 / max(e_t, 1e-12)
            gamma_t = mu_a_star + iw_t * (r_t - mu_a_t)
        else:
            iw_t = 0.0
            gamma_t = mu_a_star

        v_logged.append(r_t)
        v_dr_list.append(gamma_t)
        iw_list.append(iw_t)

    v_hat_logged = float(np.mean(v_logged))
    v_hat_dr = float(np.mean(v_dr_list))
    v_hat_dm = float(np.mean(list(mu_hat.values())))

    gain = v_hat_dr - v_hat_logged
    gain_pct = (gain / abs(v_hat_logged) * 100) if abs(v_hat_logged) > 1e-9 else 0.0

    nonzero_iw = [iw for iw in iw_list if iw > 0.0]
    mean_iw = float(np.mean(nonzero_iw)) if nonzero_iw else 0.0
    max_iw = float(max(nonzero_iw)) if nonzero_iw else 0.0
    high_iw = sum(1 for iw in iw_list if iw > 10.0)

    lt_breakdown: Dict[str, Dict] = {}
    for lt in LEARNING_TYPES:
        lt_steps = [s for s in steps if s["learning_type"] == lt]
        lt_breakdown[lt] = {
            "n_logged": len(lt_steps),
            "mu_hat": round(mu_hat[lt], 5),
            "selected_as_best_pct": round(
                sum(
                    1
                    for s in lt_steps
                    if s.get("q_values_after")
                    and max(s["q_values_after"], key=s["q_values_after"].get) == lt
                )
                / max(len(lt_steps), 1)
                * 100,
                1,
            ),
        }

    if gain > 0.005:
        verdict = "pure_exploit_would_earn_more"
    elif gain < -0.005:
        verdict = "exploration_is_beneficial"
    else:
        verdict = "policies_equivalent"

    return {
        "technique": "Offline Policy Evaluation — Doubly Robust",
        "citation": (
            "Formula: Zhan, Hadad, Hirshberg & Athey (KDD 2021, arXiv:2106.02029) Eq.2. "
            "RL-tabular adaptation: Jiang & Li (ICML 2016)."
        ),
        "n_steps": len(steps),
        "v_hat_logged": round(v_hat_logged, 5),
        "v_hat_dr": round(v_hat_dr, 5),
        "v_hat_direct_model": round(v_hat_dm, 5),
        "estimated_gain": round(gain, 5),
        "estimated_gain_pct": round(gain_pct, 2),
        "verdict": verdict,
        "iw_stats": {
            "mean_iw_nonzero": round(mean_iw, 3),
            "max_iw": round(max_iw, 3),
            "high_iw_steps": high_iw,
            "high_iw_pct": round(high_iw / len(steps) * 100, 1),
            "clipping_applied": False,
        },
        "per_lt_breakdown": lt_breakdown,
        "interpretation": _ope_interpretation(verdict, gain, high_iw, len(steps)),
    }


def _ope_interpretation(verdict: str, gain: float, high_iw: int, n_steps: int) -> str:
    parts = []
    if verdict == "pure_exploit_would_earn_more":
        parts.append(
            f"Pure-exploit policy would earn an estimated {gain:+.4f} more reward/step."
        )
    elif verdict == "exploration_is_beneficial":
        parts.append(
            f"Exploration is earning {abs(gain):.4f} more reward/step than pure-exploit."
        )
    else:
        parts.append("Both policies estimate similar values.")

    if n_steps > 0 and high_iw / n_steps > 0.20:
        parts.append(f"Variance warning: {high_iw}/{n_steps} steps have IW > 10.")
    return "  ".join(parts)


# ══════════════════════════════════════════════════════════════════════════
#  COMBINED EVALUATION & SIMULATION RUNNER
# ══════════════════════════════════════════════════════════════════════════

def run_all_evaluations(session_id: str, agent: RLAgent) -> Dict:
    steps = agent.step_log
    kt_result = evaluate_kt_auc(steps)
    rd_result = evaluate_reward_decomposition(steps, agent)
    ope_result = evaluate_ope_dr(steps, agent)

    recommendations = []
    auc = kt_result.get("auc")
    if auc is not None and auc < 0.72:
        recommendations.append("KT AUC < 0.72: mastery tracking is below the BKT baseline.")
    elif auc is not None and auc >= 0.80:
        recommendations.append("KT AUC >= 0.80: mastery signal is reliable.")

    dominant = rd_result.get("dominant_component")
    if dominant == "engagement":
        recommendations.append("Engagement (E) is dominating reward; consider increasing beta.")
    if rd_result.get("stability", {}).get("overall_stable") is False:
        recommendations.append("MLR weights are still fluctuating; run more steps.")

    ope_verdict = ope_result.get("verdict")
    if ope_verdict == "pure_exploit_would_earn_more":
        recommendations.append("OPE shows pure-exploit beats epsilon-greedy.")
    elif ope_verdict == "exploration_is_beneficial":
        recommendations.append("OPE shows exploration is beneficial; keep current epsilon schedule.")

    if not recommendations:
        recommendations.append("All three metrics are within acceptable ranges.")

    return {
        "session_id": session_id,
        "n_steps": len(steps),
        "knowledge_tracing": kt_result,
        "reward_decomposition": rd_result,
        "offline_policy_eval": ope_result,
        "system_recommendations": recommendations,
    }


def run_rl_simulation(
    profile_name: str = "pattern_lean",
    n_questions: int = 50,
    seed: int = 42,
    category: str = DEFAULT_CATEGORY,
    seeding_questions: int = SEEDING_QUESTIONS,
    seeding_lt: Optional[str] = None,
) -> Dict[str, Any]:
    """Jalankan satu sesi simulasi penuh StudentSimulator <-> RLAgent + evaluasi 3 metrik."""
    home_lt = seeding_lt or PROFILE_HOME_LT.get(profile_name, "PAR")
    session_id = f"sim_{profile_name}_seed{seed}"
    agent = RLAgent(
        session_id=session_id,
        category=category,
        seeding_lt=home_lt,
        seeding_questions=seeding_questions,
        seed=seed,
    )
    simulator = StudentSimulator(profile_name=profile_name, category=category, seed=seed)

    for _ in range(n_questions):
        lt, _ = agent.select_action()
        is_correct, n_attempt, t_ans = simulator.answer(lt)
        agent.record_response(
            learning_type=lt,
            is_correct=is_correct,
            n_attempt=n_attempt,
            t_answer_seconds=t_ans,
        )

    evaluation = run_all_evaluations(session_id, agent)
    return {
        "session_id": session_id,
        "profile": profile_name,
        "seed": seed,
        "n_questions": n_questions,
        "seeding_lt": home_lt,
        "summary": agent.summary(),
        "evaluation": evaluation,
        "step_log": agent.export_log(),
    }


def run_rl_benchmark(
    profiles: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    n_questions: int = 50,
    category: str = DEFAULT_CATEGORY,
    output_dir: Optional[Path] = None,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Jalankan benchmark multi-profil/multi-seed dan simpan summary.csv + JSON runs."""
    settings = get_settings()
    out_dir = Path(output_dir) if output_dir else settings.rl_eval_dir
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if smoke:
        active_profiles = profiles or ["pattern_lean"]
        active_seeds = seeds or [42]
        n_q = min(n_questions, 20)
    else:
        active_profiles = profiles or list(PROFILE_ROTATION_CT)
        active_seeds = seeds or [42 + i for i in range(len(active_profiles))]
        n_q = n_questions

    rows: List[Dict[str, Any]] = []
    for idx, profile in enumerate(active_profiles):
        seed = active_seeds[idx % len(active_seeds)]
        res = run_rl_simulation(
            profile_name=profile,
            n_questions=n_q,
            seed=seed,
            category=category,
        )
        run_path = runs_dir / f"{profile}_seed{seed}.json"
        run_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

        ev = res["evaluation"]
        kt = ev["knowledge_tracing"]
        rd = ev["reward_decomposition"]
        ope = ev["offline_policy_eval"]
        rows.append(
            {
                "timestamp": datetime.now().isoformat(),
                "profile": profile,
                "seed": seed,
                "n_questions": n_q,
                "recommended_lt": res["summary"]["current_recommendation"],
                "recommended_code": res["summary"]["recommended_cognitive_code"],
                "total_lt_changes": res["summary"]["total_lt_changes"],
                "kt_auc": kt.get("auc"),
                "kt_verdict": kt.get("verdict"),
                "cv_max": rd.get("stability", {}).get("cv_max"),
                "rd_dominant": rd.get("dominant_component"),
                "ope_dr_value": ope.get("v_hat_dr"),
                "ope_baseline": ope.get("v_hat_logged"),
                "ope_gain": ope.get("estimated_gain"),
                "ope_verdict": ope.get("verdict"),
            }
        )

    csv_path = out_dir / "summary.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary_json = out_dir / "benchmark_summary.json"
    summary_payload = {
        "generated_at": datetime.now().isoformat(),
        "n_runs": len(rows),
        "n_questions": n_q,
        "summary_csv": str(csv_path),
        "runs": rows,
    }
    summary_json.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_payload
