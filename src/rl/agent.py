"""
src/rl/agent.py — Contextual Bandit RL Agent & SessionRegistry.

Diadaptasi dari pls-rl/pedagogy_selector.py agar terhubung langsung dengan
backend API terpadu dan mengonversi Learning Type + Mastery Level menjadi kode
kognitif 4 karakter (contoh: '2PAR', '4TGI') secara langsung.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.core.cognitive import (
    LEARNING_TYPES,
    MASTERY_LABELS,
    MASTERY_LEVEL_SCORE,
    score_to_mastery_level,
)
from src.rl.metrics import (
    N_MAX,
    MetricsTracker,
    engagement_label,
    performance_label,
)

STATE_DIM = 3
N_ACTIONS = len(LEARNING_TYPES)

EPSILON_INIT = 0.30
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.98
LEARNING_RATE = 0.05
MLR_REFIT_EVERY = 10

SEEDING_QUESTIONS = 10
SEEDING_SESSIONS = SEEDING_QUESTIONS

CONSECUTIVE_TO_PROMOTE = 1
CONSECUTIVE_TO_DEMOTE = 2
DEFAULT_CATEGORY = "Penggalang"


class RLAgent:
    """Per-session epsilon-greedy linear contextual bandit with seeding phase."""

    def __init__(
        self,
        session_id: str,
        category: str = DEFAULT_CATEGORY,
        epsilon: float = EPSILON_INIT,
        learning_rate: float = LEARNING_RATE,
        seeding_lt: Optional[str] = None,
        seeding_questions: int = SEEDING_QUESTIONS,
        seed: Optional[int] = None,
    ):
        self.session_id = session_id
        self.category = category
        self.created_at = datetime.now().isoformat()

        rng_seed = seed if seed is not None else abs(hash(session_id)) % (2**32)
        self._rng = np.random.default_rng(rng_seed)
        self.W = self._rng.uniform(0.01, 0.05, size=(N_ACTIONS, STATE_DIM))
        self.lr = learning_rate

        self.epsilon = epsilon
        self.epsilon_min = EPSILON_MIN
        self.epsilon_decay = EPSILON_DECAY

        self.seeding_lt = seeding_lt.upper() if seeding_lt else None
        self.seeding_questions = seeding_questions
        self.total_selections = 0

        self.tracker = MetricsTracker(student_id=session_id, category=category)

        self.mastery_levels: Dict[str, int] = {lt: 1 for lt in LEARNING_TYPES}
        self.question_counters: Dict[str, int] = {lt: 0 for lt in LEARNING_TYPES}
        self.consecutive_correct: Dict[str, int] = {lt: 0 for lt in LEARNING_TYPES}
        self.consecutive_wrong: Dict[str, int] = {lt: 0 for lt in LEARNING_TYPES}

        self.last_action_lt: Optional[str] = None
        self.last_action_idx: Optional[int] = None

        self.recommendation_history: List[Dict] = []
        self._last_recommendation: Optional[str] = None
        self.step_log: List[Dict] = []

    @property
    def phase(self) -> str:
        if self.seeding_lt and self.total_selections < self.seeding_questions:
            return "seeding"
        return "free"

    @property
    def seeding_remaining(self) -> int:
        if not self.seeding_lt:
            return 0
        return max(0, self.seeding_questions - self.total_selections)

    @property
    def seeding_progress_pct(self) -> float:
        if not self.seeding_lt or self.seeding_questions == 0:
            return 1.0
        return min(1.0, self.total_selections / self.seeding_questions)

    def set_seeding_lt(self, lt: str) -> None:
        lt_norm = lt.strip().upper()
        if lt_norm in LEARNING_TYPES:
            self.seeding_lt = lt_norm

    def _global_state(self) -> np.ndarray:
        return np.stack([self.tracker.states[lt].vector() for lt in LEARNING_TYPES]).mean(axis=0)

    def _current_best_lt(self) -> str:
        return LEARNING_TYPES[int(np.argmax(self.W @ self._global_state()))]

    def current_cognitive_code(self, lt: Optional[str] = None) -> str:
        """Kembalikan kode kognitif 4 karakter (level + LT), misalnya '2PAR'."""
        target_lt = (lt or self.last_action_lt or self._current_best_lt()).upper()
        if target_lt not in self.mastery_levels:
            target_lt = self._current_best_lt()
        return f"{self.mastery_levels[target_lt]}{target_lt}"

    def _record_change_if_needed(
        self,
        step_num: int,
        phase: str,
        trigger: str = "TD",
    ) -> Optional[Dict]:
        best = self._current_best_lt()
        if best == self._last_recommendation:
            return None

        qs = self.W @ self._global_state()
        change = {
            "change_index": len(self.recommendation_history) + 1,
            "step_num": step_num,
            "timestamp": datetime.now().isoformat(),
            "phase": phase,
            "from_lt": self._last_recommendation,
            "to_lt": best,
            "q_values": {lt: round(float(qs[i]), 6) for i, lt in enumerate(LEARNING_TYPES)},
            "mastery_levels": dict(self.mastery_levels),
            "epsilon": round(self.epsilon, 4),
            "trigger": trigger,
        }
        self.recommendation_history.append(change)
        self._last_recommendation = best
        return change

    def select_action(self) -> Tuple[str, int]:
        cur_phase = self.phase
        self.total_selections += 1

        if cur_phase == "seeding" and self.seeding_lt:
            lt = self.seeding_lt
            idx = LEARNING_TYPES.index(lt)
        elif float(self._rng.random()) < self.epsilon:
            idx = int(self._rng.integers(0, N_ACTIONS))
            lt = LEARNING_TYPES[idx]
        else:
            qs = self.W @ self._global_state()
            idx = int(np.argmax(qs))
            lt = LEARNING_TYPES[idx]

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.last_action_lt = lt
        self.last_action_idx = idx
        return lt, idx

    def select_cognitive_code(self) -> Tuple[str, str, int]:
        """Pilih Learning Type berikutnya sekaligus kode kognitif 4 karakter (e.g. '3TGI')."""
        lt, idx = self.select_action()
        return self.current_cognitive_code(lt), lt, idx

    def record_response(
        self,
        learning_type: str,
        is_correct: bool,
        n_attempt: int,
        t_answer_seconds: float,
        mastery_code: Optional[str] = None,
    ) -> Dict:
        lt = learning_type.strip().upper()
        if lt not in LEARNING_TYPES:
            raise ValueError(f"Unknown LT '{lt}'. Valid: {LEARNING_TYPES}")

        cur_phase = self.phase
        mastery_event = None

        if is_correct:
            self.consecutive_correct[lt] += 1
            self.consecutive_wrong[lt] = 0
            if self.consecutive_correct[lt] >= CONSECUTIVE_TO_PROMOTE:
                self.mastery_levels[lt] = min(6, self.mastery_levels[lt] + 1)
                self.consecutive_correct[lt] = 0
                mastery_event = "PROMOTE"
        else:
            self.consecutive_correct[lt] = 0
            self.consecutive_wrong[lt] += 1
            if self.consecutive_wrong[lt] >= CONSECUTIVE_TO_DEMOTE:
                self.mastery_levels[lt] = max(1, self.mastery_levels[lt] - 1)
                self.consecutive_wrong[lt] = 0
                mastery_event = "DEMOTE"

        if mastery_code is None:
            mastery_code = f"{self.mastery_levels[lt]}{lt}"

        q_idx = self.question_counters[lt]
        self.question_counters[lt] += 1

        prev_state = self._global_state()
        prev_best = self._current_best_lt()

        record = self.tracker.record_attempt(
            learning_type=lt,
            mastery_code=mastery_code,
            n_attempt=n_attempt,
            t_answer_seconds=t_answer_seconds,
            question_idx=q_idx,
            is_correct=is_correct,
        )

        action_idx = LEARNING_TYPES.index(lt)
        reward = record["reward"]
        q_pred = float(self.W[action_idx] @ prev_state)
        td_error = reward - q_pred
        self.W[action_idx] += self.lr * td_error * prev_state

        qs_after = self.W @ self._global_state()
        q_values_after = {l: round(float(qs_after[i]), 6) for i, l in enumerate(LEARNING_TYPES)}
        new_best = LEARNING_TYPES[int(np.argmax(qs_after))]
        lt_changed = new_best != prev_best

        total = len(self.tracker._reward_history)
        mlr_refitted = False
        mlr_weights = None
        trigger = "TD"
        if total > 0 and total % MLR_REFIT_EVERY == 0:
            mlr_weights = self.tracker.fit_mlr_weights()
            mlr_refitted = True
            trigger = "MLR"

        step_num = len(self.step_log) + 1
        lt_change_detail = self._record_change_if_needed(step_num, cur_phase, trigger)

        step = {
            "step_num": step_num,
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id,
            "phase": cur_phase,
            "seeding_remaining": self.seeding_remaining,
            "total_selections": self.total_selections,
            "learning_type": lt,
            "mastery_code": mastery_code,
            "mastery_level": self.mastery_levels[lt],
            "mastery_label": MASTERY_LABELS[self.mastery_levels[lt]],
            "mastery_score": record["mastery_score"],
            "performance": record["performance"],
            "performance_label": performance_label(record["performance"]),
            "engagement": record["engagement"],
            "engagement_label": engagement_label(record["engagement"]),
            "t_answer": t_answer_seconds,
            "t_expected": record["t_expected"],
            "n_attempt": n_attempt,
            "is_correct": is_correct,
            "delta_m": record["delta_m"],
            "delta_p": record["delta_p"],
            "reward": reward,
            "td_error": td_error,
            "q_pred": q_pred,
            "q_values_after": q_values_after,
            "epsilon": self.epsilon,
            "current_recommendation": new_best,
            "recommended_cognitive_code": f"{self.mastery_levels[new_best]}{new_best}",
            "lt_changed": lt_changed,
            "lt_change_detail": lt_change_detail,
            "mlr_refitted": mlr_refitted,
            "mlr_weights": mlr_weights,
            "mastery_event": mastery_event,
            "all_mastery_levels": dict(self.mastery_levels),
        }
        self.step_log.append(step)
        return step

    def q_values(self) -> Dict[str, float]:
        qs = self.W @ self._global_state()
        return {lt: float(qs[i]) for i, lt in enumerate(LEARNING_TYPES)}

    def recommend(self) -> Dict:
        qs = self.q_values()
        best = max(qs, key=qs.__getitem__)
        per_type = {}
        for lt in LEARNING_TYPES:
            s = self.tracker.states[lt]
            per_type[lt] = {
                "q_value": round(qs[lt], 5),
                "mastery_score": round(s.mastery_score, 3),
                "mastery_level": self.mastery_levels[lt],
                "mastery_label": MASTERY_LABELS[self.mastery_levels[lt]],
                "performance": round(s.performance, 3),
                "performance_label": performance_label(s.performance),
                "engagement": round(s.engagement, 3),
                "engagement_label": engagement_label(s.engagement),
                "n_attempts_total": self.question_counters[lt],
                "consecutive_correct": self.consecutive_correct[lt],
                "consecutive_wrong": self.consecutive_wrong[lt],
            }
        return {
            "session_id": self.session_id,
            "recommended_lt": best,
            "recommended_cognitive_code": f"{self.mastery_levels[best]}{best}",
            "epsilon": round(self.epsilon, 4),
            "per_type": per_type,
            "reward_weights": {
                "beta0": round(self.tracker.beta0, 4),
                "alpha": round(self.tracker.alpha, 4),
                "beta": round(self.tracker.beta, 4),
                "gamma": round(self.tracker.gamma, 4),
            },
        }

    def summary(self) -> Dict:
        best_lt = self._current_best_lt()
        return {
            "session_id": self.session_id,
            "category": self.category,
            "created_at": self.created_at,
            "epsilon": round(self.epsilon, 4),
            "total_steps": len(self.step_log),
            "phase": self.phase,
            "seeding_lt": self.seeding_lt,
            "seeding_questions": self.seeding_questions,
            "seeding_remaining": self.seeding_remaining,
            "seeding_progress_pct": round(self.seeding_progress_pct * 100, 1),
            "total_selections": self.total_selections,
            "total_lt_changes": len(self.recommendation_history),
            "current_recommendation": best_lt,
            "recommended_cognitive_code": f"{self.mastery_levels[best_lt]}{best_lt}",
            "recommendation_history": self.recommendation_history,
            "recommendation": self.recommend(),
            "current_metrics": self.tracker.get_all_metrics(),
            "mastery_progression": {
                lt: {
                    "level": self.mastery_levels[lt],
                    "label": MASTERY_LABELS[self.mastery_levels[lt]],
                    "score": MASTERY_LEVEL_SCORE[self.mastery_levels[lt]],
                    "streak": self.consecutive_correct[lt],
                    "wrong_streak": self.consecutive_wrong[lt],
                    "questions_answered": self.question_counters[lt],
                }
                for lt in LEARNING_TYPES
            },
            "bandit_W": self.W.tolist(),
            "last_action": {"lt": self.last_action_lt, "idx": self.last_action_idx},
        }

    def export_log(self) -> List[Dict]:
        return self.step_log


class SessionRegistry:
    """Manages RLAgent instances keyed by session_id."""

    def __init__(self, log_dir: Optional[str] = None):
        self._agents: Dict[str, RLAgent] = {}
        self.log_dir = log_dir
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    def get_agent(
        self,
        session_id: str,
        category: str = DEFAULT_CATEGORY,
        seeding_lt: Optional[str] = None,
        seeding_questions: int = SEEDING_QUESTIONS,
    ) -> RLAgent:
        if session_id not in self._agents:
            self._agents[session_id] = RLAgent(
                session_id=session_id,
                category=category,
                seeding_lt=seeding_lt,
                seeding_questions=seeding_questions,
            )
        elif seeding_lt and self._agents[session_id].seeding_lt is None:
            self._agents[session_id].set_seeding_lt(seeding_lt)
        return self._agents[session_id]

    def has_session(self, session_id: str) -> bool:
        return session_id in self._agents

    def delete_session(self, session_id: str) -> bool:
        if session_id in self._agents:
            del self._agents[session_id]
            return True
        return False

    def all_session_ids(self) -> List[str]:
        return list(self._agents.keys())

    def global_stats(self) -> Dict:
        total_steps = sum(len(a.step_log) for a in self._agents.values())
        recommendations: Dict[str, int] = {}
        phases: Dict[str, int] = {}
        for agent in self._agents.values():
            lt = agent._current_best_lt()
            recommendations[lt] = recommendations.get(lt, 0) + 1
            p = agent.phase
            phases[p] = phases.get(p, 0) + 1
        return {
            "active_sessions": len(self._agents),
            "total_steps": total_steps,
            "lt_recommendations": recommendations,
            "phase_counts": phases,
        }

    def refit_all_weights(self) -> Dict[str, Dict]:
        results = {}
        for sid, agent in self._agents.items():
            if len(agent.tracker._reward_history) >= 4:
                results[sid] = agent.tracker.fit_mlr_weights()
        return results

    def save_logs(self) -> None:
        if not self.log_dir:
            return
        for sid, agent in self._agents.items():
            path = os.path.join(self.log_dir, f"rl_log_{sid}.json")
            try:
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(agent.export_log(), f, indent=2, ensure_ascii=False)
            except Exception as exc:
                print(f"[RL] Save failed for {sid}: {exc}")


registry = SessionRegistry()

ACTIONS = LEARNING_TYPES


class StudentState:
    """Backward-compatible wrapper untuk kode lama."""

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self._agent = registry.get_agent(session_id)

    @property
    def mastery(self) -> float:
        return float(self._agent._global_state()[0])

    @property
    def performance(self) -> float:
        return float(self._agent._global_state()[1])

    @property
    def engagement(self) -> float:
        return float(self._agent._global_state()[2])

    def vector(self) -> np.ndarray:
        return self._agent._global_state()


def select_pedagogy(student: StudentState) -> Tuple[str, int]:
    return registry.get_agent(student.session_id).select_action()


def update_after_response(student, action_idx, new_mastery, new_perf, new_eng) -> float:
    del new_eng
    lt = LEARNING_TYPES[action_idx]
    agent = registry.get_agent(student.session_id)
    level = score_to_mastery_level(new_mastery)
    code = f"{level}{lt}"
    n_att = max(1, round((1.0 - new_perf) * (N_MAX - 1)) + 1)
    return agent.record_response(
        learning_type=lt,
        is_correct=(new_perf >= 0.75),
        n_attempt=n_att,
        t_answer_seconds=120.0,
        mastery_code=code,
    )["reward"]
