"""Pengujian unit untuk modul Reinforcement Learning dan Evaluator RL."""

from __future__ import annotations

from pathlib import Path

from src.evaluation.rl_evaluator import (
    evaluate_kt_auc,
    evaluate_ope_dr,
    evaluate_reward_decomposition,
    run_all_evaluations,
    run_rl_benchmark,
    run_rl_simulation,
)
from src.rl.agent import RLAgent, SessionRegistry
from src.rl.metrics import MetricsTracker, compute_metrics_from_dict
from src.rl.simulator import PROFILES, StudentSimulator


def test_metrics_tracker_and_dict_helper():
    tracker = MetricsTracker(student_id="s-01", category="Penggalang")
    rec = tracker.record_attempt("PAR", "2PAR", n_attempt=1, t_answer_seconds=60.0, is_correct=True)
    assert rec["mastery_level"] == 2
    assert rec["performance"] == 1.0
    assert rec["engagement"] > 0.0

    wrong_rec = tracker.record_attempt("PAR", "2PAR", n_attempt=4, t_answer_seconds=20.0, is_correct=False)
    assert wrong_rec["engagement"] == 0.0

    flat = compute_metrics_from_dict(
        {"mastery_code": "4PAR", "n_attempt": 2, "t_answer_seconds": 75.0}
    )
    assert flat["learning_type"] == "PAR"
    assert flat["mastery_level"] == 4


def test_rl_agent_seeding_and_progression():
    agent = RLAgent(session_id="test-sess", seeding_lt="PAR", seeding_questions=3, seed=42)
    assert agent.phase == "seeding"
    for _ in range(3):
        lt, _ = agent.select_action()
        assert lt == "PAR"
        step = agent.record_response("PAR", is_correct=True, n_attempt=1, t_answer_seconds=45.0)
        assert step["mastery_event"] == "PROMOTE"
    assert agent.phase == "free"
    assert agent.mastery_levels["PAR"] == 4

    # 2 consecutive wrong answers -> DEMOTE
    agent.record_response("PAR", is_correct=False, n_attempt=4, t_answer_seconds=90.0)
    step2 = agent.record_response("PAR", is_correct=False, n_attempt=5, t_answer_seconds=100.0)
    assert step2["mastery_event"] == "DEMOTE"
    assert agent.mastery_levels["PAR"] == 3


def test_consolidated_simulator_profiles():
    # Pastikan profil dari profiles_new.py maupun profiles_ct.py sama-sama tersedia
    for required in ("pattern_lean", "decomposition_lean", "beginner", "advanced", "confused", "student_tgi"):
        assert required in PROFILES
        sim = StudentSimulator(required, seed=123)
        is_correct, n_att, t_ans = sim.answer("PAR")
        assert isinstance(is_correct, bool)
        assert 1 <= n_att <= 5
        assert t_ans > 0


def test_rl_simulation_and_three_paper_metrics(tmp_path: Path):
    res = run_rl_simulation(profile_name="pattern_lean", n_questions=35, seed=42)
    ev = res["evaluation"]
    assert ev["n_steps"] == 35
    assert ev["knowledge_tracing"]["auc"] is not None
    assert ev["reward_decomposition"]["n_mlr_refits"] >= 3
    assert ev["offline_policy_eval"]["v_hat_dr"] is not None

    # Uji benchmark runner menulis CSV & JSON
    bench = run_rl_benchmark(
        profiles=["pattern_lean"],
        seeds=[42],
        n_questions=20,
        output_dir=tmp_path,
        smoke=True,
    )
    assert bench["n_runs"] == 1
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "benchmark_summary.json").exists()

    # Uji SessionRegistry
    reg = SessionRegistry(log_dir=str(tmp_path))
    a = reg.get_agent("mhs-1", seeding_lt="TAR")
    a.select_action()
    a.record_response("TAR", True, 1, 50.0)
    assert reg.global_stats()["active_sessions"] == 1
    assert evaluate_kt_auc(a.step_log)["auc"] is None  # terlalu sedikit step
    assert "current_weights" in evaluate_reward_decomposition(a.step_log, a)
    assert "error" in evaluate_ope_dr(a.step_log, a)
    assert "system_recommendations" in run_all_evaluations("mhs-1", a)
