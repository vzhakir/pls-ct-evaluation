"""
src/rl/simulator.py — Konsolidasi Student Profiles & StudentSimulator.

Menggabungkan seluruh profil dari pls-rl/simulate_rl/profiles.py,
profiles_new.py, dan profiles_ct.py ke dalam satu modul tunggal tanpa duplikasi.
"""

from __future__ import annotations

import json
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.core.cognitive import LEARNING_TYPES
from src.rl.metrics import CATEGORY_CONFIG

PROFILES: Dict[str, Dict] = {
    # ── Ability-based (profiles_ct.py) ────────────────────────────────────────
    "beginner": {
        "label": "Beginner Student",
        "desc": "Kemampuan rendah di semua LT (Corbett & Anderson 1994).",
        "lt": {lt: {"p_correct": 0.30, "speed": 0.90} for lt in LEARNING_TYPES},
        "noise": 0.12,
    },
    "intermediate": {
        "label": "Intermediate Student",
        "desc": "Kemampuan sedang di semua LT (Corbett & Anderson 1994).",
        "lt": {lt: {"p_correct": 0.52, "speed": 0.72} for lt in LEARNING_TYPES},
        "noise": 0.18,
    },
    "advanced": {
        "label": "Advanced Student",
        "desc": "Kemampuan tinggi di semua LT (Piech et al. 2015).",
        "lt": {lt: {"p_correct": 0.75, "speed": 0.50} for lt in LEARNING_TYPES},
        "noise": 0.10,
    },
    "balanced": {
        "label": "Balanced Student",
        "desc": "Kemampuan merata di semua dimensi CT (Brennan & Resnick 2012).",
        "lt": {lt: {"p_correct": 0.50, "speed": 0.70} for lt in LEARNING_TYPES},
        "noise": 0.20,
    },
    # ── Base & Legacy Profiles (profiles_new.py) ──────────────────────────────
    "random": {
        "label": "Random Student",
        "desc": "Equal ability across all LTs — forces maximum exploration.",
        "lt": {lt: {"p_correct": 0.50, "speed": 0.70} for lt in LEARNING_TYPES},
        "noise": 0.25,
    },
    "tgi_lean": {
        "label": "Slight TGI/TGR tendency",
        "desc": "Marginally better at group-individual formats.",
        "lt": {
            "PAR": {"p_correct": 0.48, "speed": 0.80},
            "TAR": {"p_correct": 0.45, "speed": 0.82},
            "PAI": {"p_correct": 0.50, "speed": 0.78},
            "TAI": {"p_correct": 0.44, "speed": 0.83},
            "TGR": {"p_correct": 0.62, "speed": 0.60},
            "TGI": {"p_correct": 0.67, "speed": 0.55},
            "PGR": {"p_correct": 0.58, "speed": 0.63},
            "PGI": {"p_correct": 0.63, "speed": 0.58},
        },
        "noise": 0.18,
    },
    "par_lean": {
        "label": "Slight PAR/PAI tendency",
        "desc": "Marginally better at practical-individual formats.",
        "lt": {
            "PAR": {"p_correct": 0.68, "speed": 0.55},
            "TAR": {"p_correct": 0.50, "speed": 0.75},
            "PAI": {"p_correct": 0.65, "speed": 0.58},
            "TAI": {"p_correct": 0.48, "speed": 0.78},
            "TGR": {"p_correct": 0.52, "speed": 0.72},
            "TGI": {"p_correct": 0.49, "speed": 0.76},
            "PGR": {"p_correct": 0.54, "speed": 0.70},
            "PGI": {"p_correct": 0.51, "speed": 0.73},
        },
        "noise": 0.18,
    },
    "theoretical_lean": {
        "label": "Slight TAR/TAI tendency",
        "desc": "Marginally better at theoretical formats.",
        "lt": {
            "PAR": {"p_correct": 0.50, "speed": 0.74},
            "TAR": {"p_correct": 0.66, "speed": 0.57},
            "PAI": {"p_correct": 0.52, "speed": 0.72},
            "TAI": {"p_correct": 0.64, "speed": 0.58},
            "TGR": {"p_correct": 0.49, "speed": 0.76},
            "TGI": {"p_correct": 0.47, "speed": 0.78},
            "PGR": {"p_correct": 0.53, "speed": 0.71},
            "PGI": {"p_correct": 0.50, "speed": 0.74},
        },
        "noise": 0.18,
    },
    # ── Trajectory & Noise Profiles ───────────────────────────────────────────
    "improving": {
        "label": "Improving Student",
        "desc": "Starts weak, steadily improves across all LTs within each session.",
        "lt": {lt: {"p_correct": 0.28, "speed": 0.95} for lt in LEARNING_TYPES},
        "noise": 0.15,
        "improvement_rate": 0.018,
    },
    "fast_learner": {
        "label": "Fast Learner",
        "desc": "Mulai rendah tetapi berkembang cepat tiap soal (VanLehn 2006).",
        "lt": {lt: {"p_correct": 0.30, "speed": 0.85} for lt in LEARNING_TYPES},
        "noise": 0.12,
        "improvement_rate": 0.022,
    },
    "slow_learner": {
        "label": "Slow Learner",
        "desc": "Mulai rendah dengan peningkatan lambat (VanLehn 2006).",
        "lt": {lt: {"p_correct": 0.32, "speed": 0.92} for lt in LEARNING_TYPES},
        "noise": 0.10,
        "improvement_rate": 0.005,
    },
    "volatile": {
        "label": "Volatile Student",
        "desc": "High variance — tests agent robustness to noise.",
        "lt": {lt: {"p_correct": 0.52, "speed": 0.72} for lt in LEARNING_TYPES},
        "noise": 0.35,
    },
    "confused": {
        "label": "Confused / Misconception Student",
        "desc": "Pemahaman parsial dan tidak konsisten (Brown & Burton 1978).",
        "lt": {
            "PAR": {"p_correct": 0.70, "speed": 0.55},
            "TAR": {"p_correct": 0.25, "speed": 0.95},
            "PAI": {"p_correct": 0.30, "speed": 0.90},
            "TAI": {"p_correct": 0.72, "speed": 0.53},
            "TGR": {"p_correct": 0.28, "speed": 0.92},
            "TGI": {"p_correct": 0.68, "speed": 0.57},
            "PGR": {"p_correct": 0.26, "speed": 0.94},
            "PGI": {"p_correct": 0.65, "speed": 0.60},
        },
        "noise": 0.20,
    },
    # ── Cognitive-dimension / CT-Pillar Lean Profiles ─────────────────────────
    "pattern_lean": {
        "label": "Pattern Recognition Strong",
        "desc": "Strong on Pengenalan Pola LTs (PAR, TAR, PAI, TAI); weak on Dekomposisi.",
        "lt": {
            "PAR": {"p_correct": 0.75, "speed": 0.52},
            "TAR": {"p_correct": 0.75, "speed": 0.52},
            "PAI": {"p_correct": 0.75, "speed": 0.52},
            "TAI": {"p_correct": 0.75, "speed": 0.52},
            "TGR": {"p_correct": 0.28, "speed": 0.88},
            "TGI": {"p_correct": 0.28, "speed": 0.88},
            "PGR": {"p_correct": 0.28, "speed": 0.88},
            "PGI": {"p_correct": 0.28, "speed": 0.88},
        },
        "noise": 0.18,
    },
    "decomp_lean": {
        "label": "Decomposition Strong",
        "desc": "Strong on Dekomposisi LTs (TGR, TGI, PGR, PGI); weak on Pengenalan Pola.",
        "lt": {
            "PAR": {"p_correct": 0.28, "speed": 0.88},
            "TAR": {"p_correct": 0.28, "speed": 0.88},
            "PAI": {"p_correct": 0.28, "speed": 0.88},
            "TAI": {"p_correct": 0.28, "speed": 0.88},
            "TGR": {"p_correct": 0.75, "speed": 0.52},
            "TGI": {"p_correct": 0.75, "speed": 0.52},
            "PGR": {"p_correct": 0.75, "speed": 0.52},
            "PGI": {"p_correct": 0.75, "speed": 0.52},
        },
        "noise": 0.18,
    },
    "recursive_lean": {
        "label": "Recursion Strong",
        "desc": "Strong on Rekursi LTs (PAR, TAR, TGR, PGR); weak on Iterasi LTs.",
        "lt": {
            "PAR": {"p_correct": 0.75, "speed": 0.52},
            "TAR": {"p_correct": 0.75, "speed": 0.52},
            "TGR": {"p_correct": 0.75, "speed": 0.52},
            "PGR": {"p_correct": 0.75, "speed": 0.52},
            "PAI": {"p_correct": 0.28, "speed": 0.88},
            "TAI": {"p_correct": 0.28, "speed": 0.88},
            "TGI": {"p_correct": 0.28, "speed": 0.88},
            "PGI": {"p_correct": 0.28, "speed": 0.88},
        },
        "noise": 0.18,
    },
    "iterative_lean": {
        "label": "Iteration Strong",
        "desc": "Strong on Iterasi LTs (PAI, TAI, TGI, PGI); weak on Rekursi LTs.",
        "lt": {
            "PAI": {"p_correct": 0.75, "speed": 0.52},
            "TAI": {"p_correct": 0.75, "speed": 0.52},
            "TGI": {"p_correct": 0.75, "speed": 0.52},
            "PGI": {"p_correct": 0.75, "speed": 0.52},
            "PAR": {"p_correct": 0.28, "speed": 0.88},
            "TAR": {"p_correct": 0.28, "speed": 0.88},
            "TGR": {"p_correct": 0.28, "speed": 0.88},
            "PGR": {"p_correct": 0.28, "speed": 0.88},
        },
        "noise": 0.18,
    },
    "abstract_lean": {
        "label": "Abstraction Strong",
        "desc": "Strong on Abstraksi LTs (TAR, TAI) only; mid on others.",
        "lt": {
            "TAR": {"p_correct": 0.80, "speed": 0.45},
            "TAI": {"p_correct": 0.80, "speed": 0.45},
            "PAR": {"p_correct": 0.45, "speed": 0.78},
            "PAI": {"p_correct": 0.45, "speed": 0.78},
            "TGR": {"p_correct": 0.45, "speed": 0.78},
            "TGI": {"p_correct": 0.45, "speed": 0.78},
            "PGR": {"p_correct": 0.45, "speed": 0.78},
            "PGI": {"p_correct": 0.45, "speed": 0.78},
        },
        "noise": 0.16,
    },
    "algorithm_lean": {
        "label": "Algorithm Design Strong",
        "desc": "Kuat pada dimensi Algoritmik (PAR, PAI, TGR, TGI); sedang pada LT lain.",
        "lt": {
            "PAR": {"p_correct": 0.75, "speed": 0.50},
            "PAI": {"p_correct": 0.75, "speed": 0.50},
            "TGR": {"p_correct": 0.75, "speed": 0.50},
            "TGI": {"p_correct": 0.75, "speed": 0.50},
            "TAR": {"p_correct": 0.40, "speed": 0.82},
            "TAI": {"p_correct": 0.40, "speed": 0.82},
            "PGR": {"p_correct": 0.40, "speed": 0.82},
            "PGI": {"p_correct": 0.40, "speed": 0.82},
        },
        "noise": 0.17,
    },
    "generalize_lean": {
        "label": "Generalisation Strong",
        "desc": "Strong on Generalisasi LTs (PGR, PGI) only; mid on others.",
        "lt": {
            "PGR": {"p_correct": 0.80, "speed": 0.45},
            "PGI": {"p_correct": 0.80, "speed": 0.45},
            "PAR": {"p_correct": 0.45, "speed": 0.78},
            "TAR": {"p_correct": 0.45, "speed": 0.78},
            "PAI": {"p_correct": 0.45, "speed": 0.78},
            "TAI": {"p_correct": 0.45, "speed": 0.78},
            "TGR": {"p_correct": 0.45, "speed": 0.78},
            "TGI": {"p_correct": 0.45, "speed": 0.78},
        },
        "noise": 0.16,
    },
    "pai_misfit": {
        "label": "PAI Mismatch -> TAR",
        "desc": "Labelled PAI but is actually a TAR learner.",
        "lt": {
            "PAR": {"p_correct": 0.42, "speed": 0.82},
            "TAR": {"p_correct": 0.88, "speed": 0.32},
            "PAI": {"p_correct": 0.18, "speed": 1.25},
            "TAI": {"p_correct": 0.38, "speed": 0.88},
            "TGR": {"p_correct": 0.30, "speed": 0.98},
            "TGI": {"p_correct": 0.28, "speed": 1.02},
            "PGR": {"p_correct": 0.32, "speed": 0.96},
            "PGI": {"p_correct": 0.29, "speed": 1.00},
        },
        "noise": 0.09,
    },
    "par_tar_student": {
        "label": "PAR/TAR student",
        "desc": "High ability on both PAR and TAR; average on remaining LTs.",
        "lt": {
            "PAR": {"p_correct": 0.82, "speed": 0.40},
            "TAR": {"p_correct": 0.78, "speed": 0.43},
            "PAI": {"p_correct": 0.45, "speed": 0.80},
            "TAI": {"p_correct": 0.42, "speed": 0.82},
            "TGR": {"p_correct": 0.44, "speed": 0.81},
            "TGI": {"p_correct": 0.41, "speed": 0.84},
            "PGR": {"p_correct": 0.46, "speed": 0.79},
            "PGI": {"p_correct": 0.43, "speed": 0.82},
        },
        "noise": 0.10,
    },
}

# Alias dari profiles_ct.py agar kompatibel 100%
PROFILES["decomposition_lean"] = PROFILES["decomp_lean"]
PROFILES["abstraction_lean"] = PROFILES["abstract_lean"]


def _shared_dims(lt1: str, lt2: str) -> int:
    return sum(a == b for a, b in zip(lt1, lt2))


for _home_lt in LEARNING_TYPES:
    _cfg: Dict = {}
    for _lt in LEARNING_TYPES:
        _shared = _shared_dims(_home_lt, _lt)
        if _shared == 3:
            _p, _spd = 0.78, 0.40
        elif _shared == 2:
            _p, _spd = 0.63, 0.55
        elif _shared == 1:
            _p, _spd = 0.52, 0.70
        else:
            _p, _spd = 0.42, 0.82
        _cfg[_lt] = {"p_correct": _p, "speed": _spd}
    PROFILES[f"student_{_home_lt.lower()}"] = {
        "label": f"{_home_lt}-type student",
        "desc": f"Natural fit is {_home_lt}; p_correct scales by shared cognitive dimensions.",
        "lt": _cfg,
        "noise": 0.12,
    }

PROFILE_HOME_LT: Dict[str, str] = {
    "beginner": "PAR",
    "intermediate": "PAR",
    "advanced": "PAR",
    "balanced": "PAR",
    "par_tar_student": "PAR",
    "tgi_lean": "TGI",
    "par_lean": "PAR",
    "theoretical_lean": "TAR",
    "pattern_lean": "PAR",
    "decomp_lean": "TGI",
    "decomposition_lean": "TGI",
    "recursive_lean": "PAR",
    "iterative_lean": "PAI",
    "abstract_lean": "TAR",
    "abstraction_lean": "TAR",
    "algorithm_lean": "PAR",
    "generalize_lean": "PGR",
    "fast_learner": "PAR",
    "slow_learner": "PAR",
    "confused": "PAR",
    "volatile": "PAR",
    "pai_misfit": "PAI",
    **{f"student_{lt.lower()}": lt for lt in LEARNING_TYPES},
}

PROFILE_ROTATION_CT: List[str] = [
    "beginner",
    "intermediate",
    "advanced",
    "pattern_lean",
    "decomposition_lean",
    "abstraction_lean",
    "fast_learner",
    "confused",
]

RADAR_RING_ORDERS: Dict[str, list] = {
    "student_tgi": [
        ("TGI", 6), ("PAI", 5), ("TGR", 4), ("PGI", 3),
        ("PGR", 2), ("TAI", 2), ("TAR", 2), ("PAR", 1),
    ],
}
RADAR_CLOCKWISE = ["TGI", "PAR", "TGR", "TAI", "TAR", "PGI", "PGR", "PAI"]


class StudentSimulator:
    """Simulates a student's answer behaviour based on a cognitive/CT profile."""

    def __init__(
        self,
        profile_name: str,
        category: str = "Penggalang",
        seed: Optional[int] = None,
        ai_sim: bool = False,
        api_key: str = "",
    ):
        if profile_name not in PROFILES:
            raise ValueError(
                f"Unknown profile '{profile_name}'. Valid: {sorted(PROFILES.keys())}"
            )
        self.profile_name = profile_name
        self.profile = PROFILES[profile_name]
        self.category = category
        self.ai_sim = ai_sim
        self.api_key = api_key
        self.question_num = 0
        self._py_rng = random.Random(seed)

        total_s, n_q = CATEGORY_CONFIG[category]
        self.t_expected = total_s / n_q

    def answer(self, lt: str) -> Tuple[bool, int, float]:
        self.question_num += 1
        lt_profile = self.profile["lt"][lt.upper()]
        p = float(lt_profile["p_correct"])
        noise_std = float(self.profile.get("noise", 0.18))

        if "improvement_rate" in self.profile:
            p = min(0.88, p + self.profile["improvement_rate"] * self.question_num)

        p = float(np.clip(p + self._py_rng.gauss(0, noise_std), 0.05, 0.95))

        if self.ai_sim and self.api_key:
            p = self._ai_adjust_p(lt, p)

        is_correct = self._py_rng.random() < p
        n_attempt = (
            (1 if self._py_rng.random() > (1 - p) * 0.5 else 2)
            if is_correct
            else self._py_rng.randint(2, 5)
        )

        speed = float(lt_profile["speed"])
        ratio = float(np.clip(speed + self._py_rng.gauss(0, noise_std * 0.6), 0.15, 1.40))
        t_ans = ratio * self.t_expected
        return is_correct, n_attempt, t_ans

    def _ai_adjust_p(self, lt: str, base_p: float) -> float:
        try:
            import urllib.request

            body = json.dumps(
                {
                    "model": "claude-haiku-4-5-20251001",
                    "max_tokens": 100,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Student profile '{self.profile['label']}': {self.profile['desc']}. "
                                f"Answering LT '{lt}' question #{self.question_num}. "
                                f"Base p_correct: {base_p:.2f}. Return ONLY a float 0.0-1.0."
                            ),
                        }
                    ],
                }
            ).encode()
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return max(
                    0.05,
                    min(0.95, float(json.loads(resp.read())["content"][0]["text"].strip())),
                )
        except Exception:
            return base_p
