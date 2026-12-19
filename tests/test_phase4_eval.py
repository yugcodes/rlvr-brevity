"""Stage 4A unit tests: Physics dimensional/unit/symbolic grader + Phase 4 round-trip reconstruction."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from rlvr.phase4_eval import (
    EVALUATOR_VERSION,
    build_benchmark_summary_from_rows,
    build_microscope_summary_from_rows,
    classify_outcome_4way,
    parse_checkpoint_identity,
    reconstruct_benchmark_summary,
    reconstruct_microscope_summary,
)
from rlvr.physics_eval import (
    parse_unit_expression,
    split_quantity_and_unit,
    verify_physics_response,
)


def test_physics_unit_dimensional_conversions():
    # 9.8 m/s^2 == 980 cm/s^2
    res = verify_physics_response(
        gold=r"9.8 \mathrm{m/s^2}",
        response_text=r"Therefore the acceleration is $\boxed{980 \text{ cm}\cdot\text{s}^{-2}}$.",
        truncated=False,
    )
    assert res["correct"] is True
    assert res["parser_status"] == "graded_numeric_si"

    # 1 eV == 1.602e-19 J
    res_ev = verify_physics_response(
        gold=r"1 \mathrm{eV}",
        response_text=r"$\boxed{1.602 \times 10^{-19} \mathrm{J}}$",
        truncated=False,
    )
    assert res_ev["correct"] is True

    # 36 km/h == 10 m/s
    res_v = verify_physics_response(
        gold="10",
        gold_unit="m/s",
        response_text=r"$\boxed{36 \mathrm{km/h}}$",
        truncated=False,
    )
    assert res_v["correct"] is True

    # Density compound fraction unit: 2022.2 kg/m^3 == 2.0222 g/cm^3
    res_rho = verify_physics_response(
        gold="$2022.2$",
        gold_unit=r"$\frac{\mathrm{kg}}{\mathrm{m}^{3}}$",
        abs_error=0.1,
        response_text=r"$\boxed{2.0222 \mathrm{g/cm^3}}$",
        truncated=False,
    )
    assert res_rho["correct"] is True

    # Angles: 180 deg == \pi rad
    res_ang = verify_physics_response(
        gold=r"180^\circ",
        response_text=r"$\boxed{\pi \mathrm{rad}}$",
        truncated=False,
    )
    assert res_ang["correct"] is True

    # Temperature affine conversion: 0 °C == 273.15 K
    res_temp = verify_physics_response(
        gold="273.15",
        gold_unit="K",
        response_text=r"$\boxed{0^\circ \mathrm{C}}$",
        truncated=False,
    )
    assert res_temp["correct"] is True


def test_physics_wrong_dimensions_strictly_rejected():
    # Same number 9.8, wrong dimension (m/s vs m/s^2)
    res = verify_physics_response(
        gold=r"9.8 \mathrm{m/s^2}",
        response_text=r"$\boxed{9.8 \mathrm{m/s}}$",
        truncated=False,
    )
    assert res["correct"] is False
    assert res["failure_category"] == "wrong_dimensions"

    # Energy (J) vs Power (W)
    res_pw = verify_physics_response(
        gold="10",
        gold_unit="J",
        response_text=r"$\boxed{10 \mathrm{W}}$",
        truncated=False,
    )
    assert res_pw["correct"] is False
    assert res_pw["failure_category"] == "wrong_dimensions"

    # Dimensionless gold vs physical-unit prediction
    res_dim = verify_physics_response(
        gold=r"\frac{5}{2}",
        gold_unit="",
        response_text=r"$\boxed{2.5 \mathrm{m}}$",
        truncated=False,
    )
    assert res_dim["correct"] is False
    assert res_dim["failure_category"] == "wrong_dimensions"


def test_physics_numerical_tolerances_and_unit_omission():
    # Explicit OlympiadBench error=0.1: 2022.25 passes, 2022.5 fails
    ok = verify_physics_response(
        gold="$2022.2$",
        gold_unit=r"$\frac{\mathrm{kg}}{\mathrm{m}^{3}}$",
        abs_error=0.1,
        response_text=r"$\boxed{2022.25}$",
        truncated=False,
    )
    assert ok["correct"] is True
    assert ok["pred_unit_omitted"] is True

    bad = verify_physics_response(
        gold="$2022.2$",
        gold_unit=r"$\frac{\mathrm{kg}}{\mathrm{m}^{3}}$",
        abs_error=0.1,
        response_text=r"$\boxed{2022.5}$",
        truncated=False,
    )
    assert bad["correct"] is False

    # Default 1% relative tolerance: 100.8 passes, 102.0 fails
    ok_rel = verify_physics_response(gold="100", gold_unit="K", response_text=r"$\boxed{100.8 \mathrm{K}}$", truncated=False)
    bad_rel = verify_physics_response(gold="100", gold_unit="K", response_text=r"$\boxed{102.0 \mathrm{K}}$", truncated=False)
    assert ok_rel["correct"] is True
    assert bad_rel["correct"] is False
    assert ok_rel["grader_version"] == "physics_grader_v1.1"


def test_physics_small_si_scale_invariance_and_zero_gold_regression():
    """Regression suite for physics_grader_v1.1: no 1e-9 SI floor swamping small scales."""
    # Exact reported failure cases MUST be strictly rejected:
    assert verify_physics_response(gold=r"1 \mathrm{pF}", response_text=r"$\boxed{900 \mathrm{pF}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \mathrm{nm}", response_text=r"$\boxed{1.8 \mathrm{nm}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \mathrm{nC}", response_text=r"$\boxed{1.9 \mathrm{nC}}$", truncated=False)["correct"] is False

    # Cross-unit small-scale rejections and boundary passes (1% relative tol):
    assert verify_physics_response(gold=r"1 \mathrm{pF}", response_text=r"$\boxed{1.005 \mathrm{pF}}$", truncated=False)["correct"] is True
    assert verify_physics_response(gold=r"1 \mathrm{pF}", response_text=r"$\boxed{0.001 \mathrm{nF}}$", truncated=False)["correct"] is True
    assert verify_physics_response(gold=r"1 \mathrm{pF}", response_text=r"$\boxed{1.02 \mathrm{pF}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \mathrm{nm}", response_text=r"$\boxed{10 \mathrm{\AA}}$", truncated=False)["correct"] is True
    assert verify_physics_response(gold=r"1 \mathrm{nm}", response_text=r"$\boxed{1.02 \mathrm{nm}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \mathrm{eV}", response_text=r"$\boxed{10 \mathrm{eV}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \mathrm{eV}", response_text=r"$\boxed{1.6 \times 10^{-10} \mathrm{J}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \mathrm{fm}", response_text=r"$\boxed{1.5 \mathrm{fm}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \mathrm{fm}", response_text=r"$\boxed{1.008 \mathrm{fm}}$", truncated=False)["correct"] is True

    # Explicit small benchmark abs_error on nano/pico scales MUST NOT be inflated to 1e-9 SI:
    assert verify_physics_response(gold="1", gold_unit="nm", abs_error=0.05, response_text=r"$\boxed{1.04 \mathrm{nm}}$", truncated=False)["correct"] is True
    assert verify_physics_response(gold="1", gold_unit="nm", abs_error=0.05, response_text=r"$\boxed{1.06 \mathrm{nm}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold="1", gold_unit="pF", abs_error=0.02, response_text=r"$\boxed{1.05 \mathrm{pF}}$", truncated=False)["correct"] is False

    # Tiny dimensionless scientific-notation values MUST NOT be swamped by an abs floor:
    assert verify_physics_response(gold=r"1 \times 10^{-12}", response_text=r"$\boxed{9 \times 10^{-10}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"1 \times 10^{-12}", response_text=r"$\boxed{1.005 \times 10^{-12}}$", truncated=False)["correct"] is True
    assert verify_physics_response(gold=r"1 \times 10^{-12}", response_text=r"$\boxed{1.02 \times 10^{-12}}$", truncated=False)["correct"] is False

    # Exact zero gold (including small-scale unit 0 pF vs 1 pF):
    assert verify_physics_response(gold="0", response_text=r"$\boxed{0}$", truncated=False)["correct"] is True
    assert verify_physics_response(gold="0", response_text=r"$\boxed{0.01}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"0 \mathrm{pF}", response_text=r"$\boxed{0 \mathrm{nF}}$", truncated=False)["correct"] is True
    assert verify_physics_response(gold=r"0 \mathrm{pF}", response_text=r"$\boxed{1 \mathrm{pF}}$", truncated=False)["correct"] is False

    # Sign flip and Celsius same-unit comparison (0 °C vs 2 °C rejected, 0 °C vs 273.15 K accepted):
    assert verify_physics_response(gold=r"-1 \mathrm{nm}", response_text=r"$\boxed{1 \mathrm{nm}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"0^\circ \mathrm{C}", response_text=r"$\boxed{2^\circ \mathrm{C}}$", truncated=False)["correct"] is False
    assert verify_physics_response(gold=r"0^\circ \mathrm{C}", response_text=r"$\boxed{0^\circ \mathrm{C}}$", truncated=False)["correct"] is True


def test_physics_symbolic_multi_quantity_and_malformed():
    # Symbolic equivalence
    res_sym = verify_physics_response(
        gold=r"\boxed{\frac{1}{2} m v^2}",
        response_text=r"The kinetic energy is $\boxed{E = 0.5 m v^2}$.",
        truncated=False,
    )
    assert res_sym["correct"] is True

    # Multi-quantity tuple matching and arity mismatch
    res_mq_ok = verify_physics_response(
        gold=r"(9.8 \mathrm{m/s^2}, 10 \mathrm{m/s})",
        response_text=r"$\boxed{(980 \mathrm{cm/s^2}, 36 \mathrm{km/h})}$",
        truncated=False,
    )
    assert res_mq_ok["correct"] is True

    res_mq_bad = verify_physics_response(
        gold=r"(9.8 \mathrm{m/s^2}, 10 \mathrm{m/s})",
        response_text=r"$\boxed{9.8 \mathrm{m/s^2}}$",
        truncated=False,
    )
    assert res_mq_bad["correct"] is False
    assert res_mq_bad["parser_status"] == "multi_quantity_arity_mismatch"

    # Truncated and malformed boxes rejected
    res_tr = verify_physics_response(gold="5", response_text=r"$\boxed{5}$", truncated=True)
    assert res_tr["correct"] is False and res_tr["failure_category"] == "truncation"

    res_mal = verify_physics_response(gold="5", response_text=r"$\boxed{5", truncated=False)
    assert res_mal["correct"] is False and res_mal["failure_category"] == "extraction_malformed"


def test_4way_outcome_classification_and_identity():
    assert classify_outcome_4way(correct=True, truncated=False, rep4=0.10, positive_label="recovered") == "recovered"
    assert classify_outcome_4way(correct=False, truncated=False, rep4=0.10, positive_label="recovered") == "completed_incorrect"
    assert classify_outcome_4way(correct=False, truncated=True, rep4=0.58, positive_label="recovered") == "repetitive_truncation"
    assert classify_outcome_4way(correct=False, truncated=True, rep4=0.579, positive_label="recovered") == "non_repetitive_truncation"
    assert parse_checkpoint_identity("pi0_deepseek_1p5b_eager") == ("pi0", None)
    assert parse_checkpoint_identity("arm3_rloo_brev_s43_step150") == ("arm3", 43)


def test_microscope_and_benchmark_roundtrip_reconstruction(tmp_path: Path):
    # Synthetic Microscope v2 round-trip check
    bank_path = tmp_path / "bank.jsonl"
    bank_entries = [
        {
            "canon_id": "p_high",
            "p50_stratum_rep1": "high_ge_0.75",
            "bank_origin": "test",
            "p50_prefix_tokens": 1000,
            "erroneous_prefix_token_ids": [1, 2, 3],
            "erroneous_prefix_tokens": 1500,
            "err_audit": {"err_prefix_has_gold_answer": False, "err_location_class": "mid"},
        },
        {
            "canon_id": "p_low",
            "p50_stratum_rep1": "low_le_0.25",
            "bank_origin": "test",
            "p50_prefix_tokens": 2000,
            "erroneous_prefix_token_ids": [4, 5, 6],
            "erroneous_prefix_tokens": 2500,
            "err_audit": {"err_prefix_has_gold_answer": False, "err_location_class": "late"},
        },
    ]
    bank_path.write_text("\n".join(json.dumps(e) for e in bank_entries) + "\n", encoding="utf-8")

    label = "arm4_pkpo_brev_s42_step150"
    dec = {"temperature": 0.8, "enforce_eager": True}
    vstop_rows = [
        {"canon_id": "p_high", "correct": True},
        {"canon_id": "p_low", "correct": False},
    ]
    p50_rows = [
        {
            "canon_id": "p_high",
            "correct": True,
            "cont_tokens": 400,
            "total_tokens": 1400,
            "truncated": False,
            "rep4": 0.12,
            "has_cjk": False,
            "outcome_4way": "correct",
            "early_stop_512": True,
            "early_stop_1024": True,
            "early_stop_2048": True,
        },
        {
            "canon_id": "p_low",
            "correct": False,
            "cont_tokens": 10288,
            "total_tokens": 12288,
            "truncated": True,
            "rep4": 0.64,
            "has_cjk": False,
            "outcome_4way": "repetitive_truncation",
            "early_stop_512": False,
            "early_stop_1024": False,
            "early_stop_2048": False,
        },
    ]
    err_rows = [
        {
            "canon_id": "p_high",
            "correct": True,
            "cont_tokens": 3000,
            "total_tokens": 4500,
            "truncated": False,
            "rep4": 0.20,
            "has_cjk": False,
            "outcome_4way": "recovered",
            "solved_by_2k": False,
            "solved_by_4k": False,
            "solved_by_6k": True,
            "solved_by_8k": True,
            "solved_by_12k": True,
        },
        {
            "canon_id": "p_low",
            "correct": True,
            "cont_tokens": 7000,
            "total_tokens": 9500,
            "truncated": False,
            "rep4": 0.30,
            "has_cjk": False,
            "outcome_4way": "recovered",
            "solved_by_2k": False,
            "solved_by_4k": False,
            "solved_by_6k": False,
            "solved_by_8k": False,
            "solved_by_12k": True,
        },
    ]
    for suf, rows in (("vstop_trajs.jsonl", vstop_rows), ("p50_trajs.jsonl", p50_rows), ("err_trajs.jsonl", err_rows)):
        (tmp_path / f"microscope_v2_{label}_{suf}").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    summary = build_microscope_summary_from_rows(
        label=label,
        model_path="/fake/model",
        bank_entries=bank_entries,
        bank_path=str(bank_path),
        bank_sha256="deadbeef",
        vstop_rows=vstop_rows,
        p50_rows=p50_rows,
        err_rows=err_rows,
        decoding_config=dec,
        elapsed_s=12.3,
    )
    assert summary["figure3_recovery"]["all_valid"]["late_recovery_gain_12k_minus_6k"]["mean"] == pytest.approx(0.5, abs=1e-4)
    (tmp_path / f"microscope_v2_{label}.json").write_text(json.dumps(summary, indent=2) + "\n")
    rebuilt = reconstruct_microscope_summary(output_dir=tmp_path, label=label, bank_path=bank_path)
    assert rebuilt["figure3_recovery"] == summary["figure3_recovery"]

    # Synthetic benchmark round-trip check
    b_rows = [
        {
            "canon_id": "q1",
            "stratum": "level_1",
            "benchmark": "math500",
            "correct": True,
            "truncated": False,
            "response_tokens": 1500,
            "rep4": 0.15,
            "has_cjk": False,
            "outcome_4way": "correct",
        },
        {
            "canon_id": "q1",
            "stratum": "level_1",
            "benchmark": "math500",
            "correct": False,
            "truncated": True,
            "response_tokens": 12288,
            "rep4": 0.62,
            "has_cjk": False,
            "outcome_4way": "repetitive_truncation",
        },
    ]
    traj_p = tmp_path / "math500_test_trajs.jsonl"
    traj_p.write_text("\n".join(json.dumps(r) for r in b_rows) + "\n")
    b_sum = build_benchmark_summary_from_rows(
        suite="math500",
        label=label,
        model_path="/fake/model",
        manifest_path="/fake/m.jsonl",
        manifest_sha256="abc",
        rows=b_rows,
        decoding_config=dec,
        elapsed_s=5.0,
    )
    sum_p = tmp_path / "math500_test.json"
    sum_p.write_text(json.dumps(b_sum, indent=2) + "\n")
    rebuilt_b = reconstruct_benchmark_summary(sum_p, traj_p)
    assert rebuilt_b["overall"] == b_sum["overall"]
    assert rebuilt_b["overall"]["pass_at_2"] == 1.0
    assert rebuilt_b["overall"]["outcome_4way"]["repetitive_truncation_rate"] == 0.5
