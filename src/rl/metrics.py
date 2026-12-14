"""
src/rl/metrics.py — Reward & State Metrics Tracker untuk Modul RL.

Diadaptasi dari pls-rl/rl_metrics.py dengan memakai definisi kognitif terpusat
dari src.core.cognitive (DRY).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.core.cognitive import (
    LEARNING_TYPES,
    MASTERY_LABELS,
    MASTERY_LEVEL_SCORE,
    mastery_score_from_code,
    parse_mastery_code,
    score_to_mastery_level,
)

N_MAX = 5

CATEGORY_CONFIG: Dict[str, Tuple[int, int]] = {
    "SiKecil": (30 * 60, 8),
    "Siaga": (40 * 60, 12),
    "Penggalang": (45 * 60, 15),
    "Penegak": (45 * 60, 15),
}


def compute_performance(n_attempt: int, n_max: int = N_MAX) -> float:
    """Normalised performance score in [0.0, 1.0]; 1 attempt = 1.0, n_max = 0.0."""
    n_attempt = max(1, min(n_attempt, n_max))
    return 1.0 - (n_attempt - 1) / (n_max - 1) if n_max > 1 else 1.0


def performance_label(pt: float) -> str:
    if pt <= 0.05:
        return "Selalu salah"
    if pt <= 0.25:
        return "Banyak salah"
    if pt <= 0.45:
        return "Rata-rata benar"
    if pt <= 0.65:
        return "Mulai konsisten benar"
    if pt <= 0.85:
        return "Konsisten benar"
    return "Selalu benar"


def compute_expected_time(
    category: str,
    question_idx: Optional[int] = None,
    historical_times: Optional[List[float]] = None,
) -> float:
    del question_idx
    if historical_times and len(historical_times) > 0:
        return float(np.mean(historical_times))
    if category not in CATEGORY_CONFIG:
        raise ValueError(
            f"Unknown category '{category}'. Valid: {list(CATEGORY_CONFIG.keys())}"
        )
    total_seconds, n_questions = CATEGORY_CONFIG[category]
    return total_seconds / n_questions


def compute_engagement(
    t_answer: float,
    t_expected: float,
    clip: bool = True,
) -> float:
    if t_expected <= 0:
        return 0.0
    et = t_answer / t_expected
    if clip:
        et = max(0.0, min(et, 1.0))
        return 1.0 - et
    return et


def engagement_label(et: float) -> str:
    if et < 0.40:
        return "Low"
    if et < 0.60:
        return "Moderate"
    return "High"


def fit_weights(
    history: List[Dict],
    ridge_lambda: float = 2.0,
    prior: Tuple[float, float, float, float] = (0.0, 0.025, 0.399, 0.204),
    min_pairs: int = 6,
    nonneg: bool = True,
) -> Tuple[float, float, float, float]:
    """Recalibrate reward weights (beta0, alpha, beta, gamma) via ridge MLR."""
    prior_vec = np.array(prior, dtype=float)
    x_rows, y_vals = [], []
    for t in range(len(history) - 1):
        cur, nxt = history[t], history[t + 1]
        x_rows.append([1.0, cur["delta_p"], cur["delta_m"], cur["engagement"]])
        if "is_correct" in nxt:
            y_vals.append(1.0 if nxt["is_correct"] else 0.0)
        else:
            y_vals.append(1.0 if (nxt["mastery_score"] - cur["mastery_score"]) > 0 else 0.0)

    if len(x_rows) < min_pairs:
        return prior

    x_mat = np.array(x_rows, dtype=float)
    y_vec = np.array(y_vals, dtype=float)

    try:
        d = x_mat.shape[1]
        a_mat = x_mat.T @ x_mat + ridge_lambda * np.eye(d)
        b_vec = x_mat.T @ y_vec + ridge_lambda * prior_vec
        betas = np.linalg.solve(a_mat, b_vec)
    except np.linalg.LinAlgError:
        return prior

    beta0, alpha, beta, gamma = (float(v) for v in betas)
    if nonneg:
        alpha, beta, gamma = max(alpha, 0.0), max(beta, 0.0), max(gamma, 0.0)
    return beta0, alpha, beta, gamma


def compute_reward(
    delta_p: float,
    delta_m: float,
    engagement: float,
    alpha: float = 0.025,
    beta: float = 0.399,
    gamma: float = 0.204,
    beta0: float = 0.0,
) -> float:
    return beta0 + alpha * delta_p + beta * delta_m + gamma * engagement


@dataclass
class LearningTypeState:
    """Tracks running metrics for one student x one learning type."""

    learning_type: str
    mastery_score: float = 0.30
    performance: float = 0.40
    engagement: float = 0.60
    mastery_level: int = 1
    attempt_history: List[Dict] = field(default_factory=list)

    def vector(self) -> np.ndarray:
        return np.array([self.mastery_score, self.performance, self.engagement])

    def update(self, new_mastery: float, new_perf: float, new_eng: float) -> Dict:
        prev = self.vector()
        self.mastery_score = new_mastery
        self.performance = new_perf
        self.engagement = new_eng
        self.mastery_level = score_to_mastery_level(new_mastery)
        current = self.vector()
        delta = current - prev
        return {
            "prev_mastery": float(prev[0]),
            "prev_performance": float(prev[1]),
            "prev_engagement": float(prev[2]),
            "delta_m": float(delta[0]),
            "delta_p": float(delta[1]),
            "engagement": float(new_eng),
        }


class MetricsTracker:
    """Per-student metrics tracker across all 8 learning types."""

    def __init__(
        self,
        student_id: str,
        category: str = "Penggalang",
        alpha: float = 0.025,
        beta: float = 0.399,
        gamma: float = 0.204,
    ):
        self.student_id = student_id
        self.category = category
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.beta0 = 0.0

        self.states: Dict[str, LearningTypeState] = {
            lt: LearningTypeState(learning_type=lt) for lt in LEARNING_TYPES
        }
        self._reward_history: List[Dict] = []
        self._question_times: Dict[str, List[float]] = {}

    def record_attempt(
        self,
        learning_type: str,
        mastery_code: str,
        n_attempt: int,
        t_answer_seconds: float,
        question_idx: Optional[int] = None,
        n_max: int = N_MAX,
        is_correct: bool = True,
    ) -> Dict:
        lt = learning_type.upper()
        if lt not in self.states:
            raise ValueError(f"Unknown learning type '{lt}'. Valid: {LEARNING_TYPES}")

        level, _ = parse_mastery_code(mastery_code)
        m_new = MASTERY_LEVEL_SCORE[level]
        p_new = compute_performance(n_attempt, n_max)

        q_key = f"{lt}_{question_idx}" if question_idx is not None else lt
        if q_key not in self._question_times:
            self._question_times[q_key] = []
        t_expected = compute_expected_time(
            self.category,
            question_idx=question_idx,
            historical_times=self._question_times[q_key] or None,
        )
        e_new = compute_engagement(t_answer_seconds, t_expected) if is_correct else 0.0
        self._question_times[q_key].append(t_answer_seconds)

        state = self.states[lt]
        deltas = state.update(m_new, p_new, e_new)

        reward = compute_reward(
            delta_p=deltas["delta_p"],
            delta_m=deltas["delta_m"],
            engagement=e_new,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            beta0=self.beta0,
        )

        record = {
            "student_id": self.student_id,
            "learning_type": lt,
            "mastery_code": mastery_code,
            "mastery_level": level,
            "mastery_score": m_new,
            "performance": p_new,
            "engagement": e_new,
            "t_answer": t_answer_seconds,
            "t_expected": t_expected,
            "n_attempt": n_attempt,
            "delta_p": deltas["delta_p"],
            "delta_m": deltas["delta_m"],
            "is_correct": bool(is_correct),
            "reward": reward,
        }
        self._reward_history.append(record)
        state.attempt_history.append(record)
        return record

    def get_current_metrics(self, learning_type: str) -> Dict:
        lt = learning_type.upper()
        s = self.states[lt]
        return {
            "student_id": self.student_id,
            "learning_type": lt,
            "mastery_score": s.mastery_score,
            "mastery_level": s.mastery_level,
            "mastery_label": MASTERY_LABELS[s.mastery_level],
            "performance": s.performance,
            "performance_label": performance_label(s.performance),
            "engagement": s.engagement,
            "engagement_label": engagement_label(s.engagement),
            "state_vector": s.vector().tolist(),
        }

    def get_all_metrics(self) -> Dict[str, Dict]:
        return {lt: self.get_current_metrics(lt) for lt in LEARNING_TYPES}

    def get_reward(self, learning_type: str) -> float:
        hist = self.states[learning_type.upper()].attempt_history
        return hist[-1]["reward"] if hist else 0.0

    def get_reward_history(self, learning_type: Optional[str] = None) -> List[Dict]:
        if learning_type is None:
            return self._reward_history
        lt = learning_type.upper()
        return [r for r in self._reward_history if r["learning_type"] == lt]

    def fit_mlr_weights(self) -> Dict:
        before = (self.beta0, self.alpha, self.beta, self.gamma)
        beta0, alpha, beta, gamma = fit_weights(self._reward_history)
        self.beta0, self.alpha, self.beta, self.gamma = beta0, alpha, beta, gamma
        return {
            "beta0": beta0,
            "alpha_perf": alpha,
            "beta_mastery": beta,
            "gamma_engagement": gamma,
            "n_samples": len(self._reward_history),
            "changed": any(abs(a - b) > 1e-6 for a, b in zip(before, (beta0, alpha, beta, gamma))),
        }

    def recommend_learning_type(self) -> Dict:
        scores = {
            lt: (
                self.alpha * s.performance
                + self.beta * s.mastery_score
                + self.gamma * s.engagement
            )
            for lt, s in self.states.items()
        }
        best_lt = max(scores, key=scores.__getitem__)
        return {
            "recommended": best_lt,
            "scores": scores,
            "weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma},
        }

    def summary(self) -> Dict:
        return {
            "student_id": self.student_id,
            "category": self.category,
            "weights": {
                "beta0": self.beta0,
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
            },
            "metrics": self.get_all_metrics(),
            "recommendation": self.recommend_learning_type(),
            "n_total_attempts": len(self._reward_history),
        }


def compute_metrics_from_dict(data: Dict, category: str = "Penggalang") -> Dict:
    mastery_code = data["mastery_code"]
    n_attempt = int(data.get("n_attempt", 1))
    t_answer = float(data["t_answer_seconds"])
    prev_m = float(data.get("prev_mastery", 0.30))
    prev_p = float(data.get("prev_performance", 0.40))
    historical_times = data.get("historical_times", None)
    alpha = float(data.get("alpha", 0.025))
    beta_w = float(data.get("beta", 0.399))
    gamma = float(data.get("gamma", 0.204))

    m_new = mastery_score_from_code(mastery_code)
    p_new = compute_performance(n_attempt)
    t_exp = compute_expected_time(category, historical_times=historical_times)
    e_new = compute_engagement(t_answer, t_exp)

    delta_m = m_new - prev_m
    delta_p = p_new - prev_p
    reward = compute_reward(delta_p, delta_m, e_new, alpha, beta_w, gamma)

    level, lt = parse_mastery_code(mastery_code)
    return {
        "learning_type": lt,
        "mastery_code": mastery_code,
        "mastery_level": level,
        "mastery_label": MASTERY_LABELS[level],
        "mastery_score": m_new,
        "performance": p_new,
        "performance_label": performance_label(p_new),
        "engagement": e_new,
        "engagement_label": engagement_label(e_new),
        "t_expected": t_exp,
        "t_answer": t_answer,
        "delta_m": delta_m,
        "delta_p": delta_p,
        "reward": reward,
    }
