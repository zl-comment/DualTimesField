"""Run Route 1 pre-registered pre-2023 validation + Route 2 (LS-ACI) stacking.

Strictly pre-2023: refuses any 2023-2024 test-split path via assert_no_test_split_path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from forecasting.aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions
from forecasting.drift_adaptation import (
    KernelRunSpec,
    assert_no_test_split_path,
    build_pre2023_timelines,
    calibrate_trajectory_identity,
    calibrate_trajectory_ls_aci,
    calibrate_trajectory_ls_cqr,
    calibrate_trajectory_r28,
    create_spawn_pool,
    paired_block_bootstrap_ci,
    run_batched_kernel_specs,
)

REGIONS = ("NSW1", "QLD1", "TAS1")
SEEDS = (2026, 2027, 2028)
CONFIG_PATH = Path("configs/fair_sota/fair_baseline_v1.yaml")
FAIR_DEV_ROOT = Path("outputs/fair_hpo_v3")
ROUTE2_FROZEN_PATH = Path("docs/research/route2_selection_frozen_20261204.json")
OUT_DIR = Path("outputs/drift_adaptation/route1_dev_20261204")
DOCS_FROZEN_PATH = Path("docs/research/route1_selection_frozen_20261204.json")
RESULT_MD_PATH = Path("docs/research/route1_rolling_gbdt_result_20261204.md")

STAGE1_CANDIDATE_PARAMS: dict[str, dict[str, Any]] = {
    "static_unif2y": {
        "kernel_id": "unif2y",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": None,
        "tau_slow_days": 1e9,
        "tau_fast_days": 1e9,
        "alpha_fast": 0.0,
        "min_weight": 0.05,
    },
    "sw_balanced": {
        "kernel_id": "balanced",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": None,
        "tau_slow_days": 540.0,
        "tau_fast_days": 56.0,
        "alpha_fast": 0.35,
        "min_weight": 0.05,
    },
    "sw_agile": {
        "kernel_id": "agile",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": None,
        "tau_slow_days": 365.0,
        "tau_fast_days": 28.0,
        "alpha_fast": 0.50,
        "min_weight": 0.05,
    },
    "roll84_unif2y": {
        "kernel_id": "unif2y",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": 84,
        "tau_slow_days": 1e9,
        "tau_fast_days": 1e9,
        "alpha_fast": 0.0,
        "min_weight": 0.05,
    },
    "roll84_balanced": {
        "kernel_id": "balanced",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": 84,
        "tau_slow_days": 540.0,
        "tau_fast_days": 56.0,
        "alpha_fast": 0.35,
        "min_weight": 0.05,
    },
    "roll84_agile": {
        "kernel_id": "agile",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": 84,
        "tau_slow_days": 365.0,
        "tau_fast_days": 28.0,
        "alpha_fast": 0.50,
        "min_weight": 0.05,
    },
    "roll42_balanced": {
        "kernel_id": "balanced",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": 42,
        "tau_slow_days": 540.0,
        "tau_fast_days": 56.0,
        "alpha_fast": 0.35,
        "min_weight": 0.05,
    },
    "roll42_agile": {
        "kernel_id": "agile",
        "mode": "weighted",
        "window_long_days": 730,
        "refit_days": 42,
        "tau_slow_days": 365.0,
        "tau_fast_days": 28.0,
        "alpha_fast": 0.50,
        "min_weight": 0.05,
    },
}

STATIC_CANDIDATES = ("static_unif2y", "sw_balanced", "sw_agile")
ROLLING_CANDIDATES = ("roll84_unif2y", "roll84_balanced", "roll84_agile", "roll42_balanced", "roll42_agile")


def _atomic_write_json(path: Path, payload: Any) -> None:
    assert_no_test_split_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _score_slice(
    q: np.ndarray,
    actual: np.ndarray,
    origin_unix: np.ndarray,
    *,
    region: str,
    tag: str,
) -> dict[str, float]:
    q_s = np.sort(np.asarray(q, dtype=np.float64), axis=-1)
    art = make_prediction_artifact(
        actual=np.asarray(actual, dtype=np.float64),
        origin_unix=np.asarray(origin_unix, dtype=np.int64),
        target_time_unix=np.asarray(origin_unix, dtype=np.int64)[:, None] + np.arange(1, 25, dtype=np.int64)[None, :] * 3600,
        quantiles=q_s,
        point=q_s[..., 2],
        quantile_levels=QUANTILE_LEVELS,
        metadata={
            "protocol_id": "route1-dev-v1",
            "split": "dev",
            "region": region,
            "seed": 2026,
            "source": tag,
            "input_hash": tag,
            "sample_hash": tag,
            "preprocessing_hash": "route1",
            "prediction_space": "raw_rrp",
            "output_type": "quantile",
        },
    )
    sc = score_predictions(art)
    return {
        "qs": float(sc["quantile_score_proxy"]),
        "mae": float(sc["mae"]),
        "rmse": float(sc["rmse_pooled"]),
        "cov80": float(sc["coverage_80"]),
        "cov90": float(sc["coverage_90"]),
        "w80": float(sc["interval_width_80"]),
        "w90": float(sc["interval_width_90"]),
    }


def _per_origin_losses(q: np.ndarray, actual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qs = np.sort(np.asarray(q, dtype=np.float64), axis=-1)
    act = np.asarray(actual, dtype=np.float64)
    levels = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    err = act[..., None] - qs
    pb = 2.0 * np.maximum(levels * err, (levels - 1.0) * err)
    return np.mean(pb, axis=(1, 2)), np.mean(np.abs(qs[..., 2] - act), axis=1)


def _max_cov_worsen(cand_by_reg: dict[str, dict[str, float]], base_by_reg: dict[str, dict[str, float]]) -> float:
    worst = -1e9
    for reg in REGIONS:
        for key, nom in (("cov80", 0.80), ("cov90", 0.90)):
            worsen = abs(cand_by_reg[reg][key] - nom) - abs(base_by_reg[reg][key] - nom)
            worst = max(worst, float(worsen))
    return worst


def _load_fair_hpo_lgbm_params_and_2022h2() -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, dict[str, np.ndarray]]]]:
    params_by_reg: dict[str, dict[str, Any]] = {}
    streams_by_reg: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for reg in REGIONS:
        m_dir = FAIR_DEV_ROOT / reg / "lightgbm"
        assert_no_test_split_path(m_dir)
        fb = json.loads((m_dir / "frozen_best.json").read_text())
        params_by_reg[reg] = dict(fb["params"])
        t_idx, r_idx = int(fb["selected_trial"]), int(fb["selected_hpo_rank"])
        warm_path = m_dir / "trials" / f"trial_{t_idx:02d}.npz"
        assert_no_test_split_path(warm_path)
        with np.load(warm_path) as zw:
            w_q = zw["quantiles"].astype(np.float64)
            w_a = zw["actual"].astype(np.float64)
            w_o = zw["origin_unix"].astype(np.int64)
        streams_by_reg[reg] = {}
        for seed in SEEDS:
            h2_path = m_dir / "topk_2022h2" / f"rank_{r_idx}_trial_{t_idx:02d}" / f"seed{seed}.npz"
            assert_no_test_split_path(h2_path)
            with np.load(h2_path) as zh:
                h2_q = zh["quantiles"].astype(np.float64)
                h2_a = zh["actual"].astype(np.float64)
                h2_o = zh["origin_unix"].astype(np.int64)
            assert int(w_o[-1]) < int(h2_o[0])
            streams_by_reg[reg][seed] = {
                "full_q": np.concatenate([w_q, h2_q], axis=0),
                "full_a": np.concatenate([w_a, h2_a], axis=0),
                "full_o": np.concatenate([w_o, h2_o], axis=0),
                "n_warm": len(w_o),
                "h2_a": h2_a,
                "h2_o": h2_o,
            }
    return params_by_reg, streams_by_reg


def _apply_calibrators(
    full_q: np.ndarray,
    full_a: np.ndarray,
    full_o: np.ndarray,
    *,
    cqr_params: dict[str, Any],
    aci_params: dict[str, Any],
) -> dict[str, np.ndarray]:
    q_id = calibrate_trajectory_identity(full_q, full_a, full_o)
    q_r28 = calibrate_trajectory_r28(full_q, full_a, full_o)
    q_cqr, _ = calibrate_trajectory_ls_cqr(full_q, full_a, full_o, **cqr_params)
    q_aci, _ = calibrate_trajectory_ls_aci(full_q, full_a, full_o, **aci_params)
    return {"Identity": q_id, "R28": q_r28, "LS-CQR": q_cqr, "LS-ACI": q_aci}


def _stage0_sanity_and_cache_check(
    cqr_params: dict[str, Any],
    aci_params: dict[str, Any],
    lgb_streams: dict[str, dict[int, dict[str, np.ndarray]]],
    timelines: dict[str, Any],
) -> dict[str, Any]:
    """Reproduce Route 2 Stage 3 FairHPO-Static-LGBM 2022H2 numbers and verify exact origin alignment."""
    cal_names = ("Identity", "R28", "LS-CQR", "LS-ACI")
    by_reg_seed: dict[str, dict[str, list[dict[str, float]]]] = {
        c: {r: [] for r in REGIONS} for c in cal_names
    }
    loss_rows: dict[str, dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]] = {
        c: {r: {} for r in REGIONS} for c in cal_names
    }

    for reg in REGIONS:
        tl22 = timelines[reg]["t_2015_2022"]
        o22 = tl22.load_origin_unix()
        w_start, w_end = tl22.warmup_bounds["2022H2"]
        sim_o22 = o22[(o22 >= w_start) & (o22 < w_end)]

        for seed in SEEDS:
            st = lgb_streams[reg][seed]
            if seed == SEEDS[0] and not np.array_equal(sim_o22, st["full_o"]):
                raise AssertionError(
                    f"Timeline warmup_bounds 2022H2 origin mismatch for {reg}: "
                    f"len(sim_o22)={len(sim_o22)} vs len(full_o)={len(st['full_o'])}"
                )
            n_warm = int(st["n_warm"])
            cal_map = _apply_calibrators(
                st["full_q"], st["full_a"], st["full_o"], cqr_params=cqr_params, aci_params=aci_params
            )
            for cname in cal_names:
                q_h2 = cal_map[cname][n_warm:]
                sc = _score_slice(q_h2, st["h2_a"], st["h2_o"], region=reg, tag=f"fair_static_{cname}_s{seed}")
                by_reg_seed[cname][reg].append(sc)
                loss_rows[cname][reg][seed] = _per_origin_losses(q_h2, st["h2_a"])

    summary = {}
    for cname in cal_names:
        per_seed_macro = []
        for s_idx in range(len(SEEDS)):
            per_seed_macro.append(
                {
                    k: float(np.mean([by_reg_seed[cname][r][s_idx][k] for r in REGIONS]))
                    for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")
                }
            )
        summary[cname] = {
            "macro": {f"{k}_mean": float(np.mean([pm[k] for pm in per_seed_macro])) for k in per_seed_macro[0]},
            "macro_sd": {
                f"{k}_std": float(np.std([pm[k] for pm in per_seed_macro], ddof=1)) for k in ("qs", "mae")
            },
            "by_region_qs": {
                r: float(np.mean([by_reg_seed[cname][r][s_idx]["qs"] for s_idx in range(len(SEEDS))])) for r in REGIONS
            },
        }

    qs_base = summary["Identity"]["macro"]["qs_mean"]
    qs_cqr = summary["LS-CQR"]["macro"]["qs_mean"]
    qs_aci = summary["LS-ACI"]["macro"]["qs_mean"]
    if abs(qs_base - 38.59) > 0.03 or abs(qs_cqr - 34.07) > 0.03 or abs(qs_aci - 33.29) > 0.03:
        raise AssertionError(
            f"Stage 0 Sanity Check mismatch: base={qs_base:.4f}, cqr={qs_cqr:.4f}, aci={qs_aci:.4f}"
        )

    print(
        f"[Stage 0 Sanity Check PASS] FairHPO-Static-LGBM 2022H2 (6099 origins exact): "
        f"base={qs_base:.3f} | LS-CQR={qs_cqr:.3f} | LS-ACI={qs_aci:.3f}",
        flush=True,
    )
    return {"summary": summary, "loss_rows": loss_rows}


def _select_stage1_winners(
    stage1_metrics: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Apply pre-registered Stage 1 feasibility + balanced ratio selection."""
    b_20 = stage1_metrics["B_lgbm"]["2020"]
    b_22 = stage1_metrics["B_lgbm"]["2022H1"]
    b_qs_20 = float(b_20["macro"]["qs"])
    b_qs_22 = float(b_22["macro"]["qs"])

    records = []
    for cname in STAGE1_CANDIDATE_PARAMS:
        m20 = stage1_metrics[cname]["2020"]
        m22 = stage1_metrics[cname]["2022H1"]
        qs20 = float(m20["macro"]["qs"])
        qs22 = float(m22["macro"]["qs"])
        r20 = qs20 / b_qs_20
        r22 = qs22 / b_qs_22
        obj = 0.5 * r20 + 0.5 * r22
        w20 = _max_cov_worsen(m20["by_region"], b_20["by_region"])
        w22 = _max_cov_worsen(m22["by_region"], b_22["by_region"])
        max_w = max(w20, w22)
        feasible = (r20 <= 1.005) and (max_w <= 0.015)
        violation = max(0.0, r20 - 1.005, max_w - 0.015)
        records.append(
            {
                "name": cname,
                "params": dict(STAGE1_CANDIDATE_PARAMS[cname]),
                "macro_qs_2020": qs20,
                "macro_mae_2020": float(m20["macro"]["mae"]),
                "macro_qs_2022H1": qs22,
                "macro_mae_2022H1": float(m22["macro"]["mae"]),
                "ratio_2020": float(r20),
                "ratio_2022H1": float(r22),
                "objective": float(obj),
                "max_cov_worsen_2020": float(w20),
                "max_cov_worsen_2022H1": float(w22),
                "max_cov_worsen": float(max_w),
                "feasible": bool(feasible),
                "violation": float(violation),
            }
        )

    def _pick(pool_names: tuple[str, ...]) -> tuple[dict[str, Any], bool, int]:
        sub = [r for r in records if r["name"] in pool_names]
        feas = [r for r in sub if r["feasible"]]
        if feas:
            winner = min(feas, key=lambda r: (r["objective"], r["name"]))
            return winner, True, len(feas)
        winner = min(sub, key=lambda r: (r["violation"], r["objective"], r["name"]))
        return winner, False, 0

    sw_win, sw_strict, sw_fc = _pick(STATIC_CANDIDATES)
    roll_win, roll_strict, roll_fc = _pick(ROLLING_CANDIDATES)
    r1_win, r1_strict, r1_fc = _pick(tuple(STAGE1_CANDIDATE_PARAMS.keys()))

    payload = {
        "protocol": "route1-dev-v1",
        "selection_folds": ["2020", "2022H1"],
        "baseline_selection": {
            "2020": b_20["macro"],
            "2022H1": b_22["macro"],
            "2020_by_region": b_20["by_region"],
            "2022H1_by_region": b_22["by_region"],
        },
        "SW_Winner": {"name": sw_win["name"], "params": sw_win["params"], "strict_feasible": sw_strict, "feasible_count": sw_fc, "metrics": sw_win},
        "Roll_Winner": {"name": roll_win["name"], "params": roll_win["params"], "strict_feasible": roll_strict, "feasible_count": roll_fc, "metrics": roll_win},
        "R1_Winner": {"name": r1_win["name"], "params": r1_win["params"], "strict_feasible": r1_strict, "feasible_count": r1_fc, "metrics": r1_win},
        "all_candidates": records,
    }
    return payload


def _build_stage1_specs(
    timelines: dict[str, Any],
    lgb_params_by_reg: dict[str, dict[str, Any]],
) -> list[KernelRunSpec]:
    specs: list[KernelRunSpec] = []
    kernel_groups = [
        ("B_unif", "static_uniform", None, 1e9, 1e9, 0.0, {None: "B_lgbm"}),
        ("unif2y", "weighted", 730, 1e9, 1e9, 0.0, {None: "static_unif2y", 84: "roll84_unif2y"}),
        ("balanced", "weighted", 730, 540.0, 56.0, 0.35, {None: "sw_balanced", 84: "roll84_balanced", 42: "roll42_balanced"}),
        ("agile", "weighted", 730, 365.0, 28.0, 0.50, {None: "sw_agile", 84: "roll84_agile", 42: "roll42_agile"}),
    ]
    for reg in REGIONS:
        for tl_key, fold in (("t_2015_2021", "2020"), ("t_2015_2022", "2022H1")):
            tl = timelines[reg][tl_key]
            sim_start, eval_end = tl.fold_bounds[fold]
            for kg_name, mode, w_long, t_slow, t_fast, a_fast, c_map in kernel_groups:
                named_map = {cad: f"{reg}_{fold}_{cname}" for cad, cname in c_map.items()}
                specs.append(
                    KernelRunSpec(
                        spec_id=f"s1_{reg}_{fold}_{kg_name}",
                        timeline=tl,
                        sim_start_unix=sim_start,
                        eval_end_unix=eval_end,
                        lgb_params=lgb_params_by_reg[reg],
                        seed=2026,
                        mode=mode,
                        cadence_to_name=named_map,
                        window_long_days=w_long,
                        tau_slow_days=t_slow,
                        tau_fast_days=t_fast,
                        alpha_fast=a_fast,
                        min_weight=0.05,
                    )
                )
    return specs


def _evaluate_stage1(
    preds: dict[str, dict[str, Any]],
    timelines: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    all_names = ("B_lgbm",) + tuple(STAGE1_CANDIDATE_PARAMS.keys())
    metrics: dict[str, dict[str, dict[str, Any]]] = {n: {} for n in all_names}
    for cname in all_names:
        for tl_key, fold in (("t_2015_2021", "2020"), ("t_2015_2022", "2022H1")):
            by_reg = {}
            for reg in REGIONS:
                key = f"{reg}_{fold}_{cname}"
                p = preds[key]
                f_start, f_end = timelines[reg][tl_key].fold_bounds[fold]
                mask = (p["origin_unix"] >= f_start) & (p["origin_unix"] < f_end)
                by_reg[reg] = _score_slice(
                    p["quantiles"][mask], p["actual"][mask], p["origin_unix"][mask], region=reg, tag=key
                )
            macro = {
                k: float(np.mean([by_reg[r][k] for r in REGIONS]))
                for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")
            }
            metrics[cname][fold] = {"macro": macro, "by_region": by_reg}
    return metrics


def _build_stage2_specs(
    timelines: dict[str, Any],
    lgb_params_by_reg: dict[str, dict[str, Any]],
    selected_models: list[str],
) -> tuple[list[KernelRunSpec], dict[str, bool]]:
    """Build grouped Stage-2 KernelRunSpecs for 2021 (seed=2026) and 2022H2 (3 seeds)."""
    # Group weighted models by kernel signature (kernel_id, window_long_days, tau_slow, tau_fast, alpha_fast, min_weight)
    has_base = "B_lgbm" in selected_models
    weighted_by_kernel: dict[tuple[Any, ...], dict[int | None, str]] = {}
    for m in selected_models:
        if m == "B_lgbm":
            continue
        p = STAGE1_CANDIDATE_PARAMS[m]
        kkey = (
            p["kernel_id"],
            p["window_long_days"],
            p["tau_slow_days"],
            p["tau_fast_days"],
            p["alpha_fast"],
            p["min_weight"],
        )
        weighted_by_kernel.setdefault(kkey, {})[p["refit_days"]] = m

    det_reg: dict[str, bool] = {}
    specs: list[KernelRunSpec] = []
    for reg in REGIONS:
        lp = lgb_params_by_reg[reg]
        is_det = float(lp.get("subsample", 1.0)) == 1.0 and float(lp.get("colsample_bytree", 1.0)) == 1.0
        det_reg[reg] = is_det
        reg_seeds_22h2 = (2026,) if is_det else SEEDS

        # 2021 fold (seed=2026)
        tl21 = timelines[reg]["t_2015_2021"]
        s21, e21 = tl21.warmup_bounds["2021"]
        if has_base:
            specs.append(
                KernelRunSpec(
                    spec_id=f"s2_{reg}_2021_s2026_B",
                    timeline=tl21,
                    sim_start_unix=s21,
                    eval_end_unix=e21,
                    lgb_params=lp,
                    seed=2026,
                    mode="static_uniform",
                    cadence_to_name={None: f"{reg}_2021_s2026_B_lgbm"},
                    window_long_days=None,
                )
            )
        for kkey, cmap in weighted_by_kernel.items():
            kid, w_long, t_s, t_f, a_f, min_w = kkey
            specs.append(
                KernelRunSpec(
                    spec_id=f"s2_{reg}_2021_s2026_{kid}",
                    timeline=tl21,
                    sim_start_unix=s21,
                    eval_end_unix=e21,
                    lgb_params=lp,
                    seed=2026,
                    mode="weighted",
                    cadence_to_name={cad: f"{reg}_2021_s2026_{cname}" for cad, cname in cmap.items()},
                    window_long_days=w_long,
                    tau_slow_days=t_s,
                    tau_fast_days=t_f,
                    alpha_fast=a_f,
                    min_weight=min_w,
                )
            )

        # 2022H2 fold (3 seeds or deterministic single-seed for NSW1)
        tl22 = timelines[reg]["t_2015_2022"]
        s22, e22 = tl22.warmup_bounds["2022H2"]
        for seed in reg_seeds_22h2:
            if has_base:
                specs.append(
                    KernelRunSpec(
                        spec_id=f"s2_{reg}_2022H2_s{seed}_B",
                        timeline=tl22,
                        sim_start_unix=s22,
                        eval_end_unix=e22,
                        lgb_params=lp,
                        seed=seed,
                        mode="static_uniform",
                        cadence_to_name={None: f"{reg}_2022H2_s{seed}_B_lgbm"},
                        window_long_days=None,
                    )
                )
            for kkey, cmap in weighted_by_kernel.items():
                kid, w_long, t_s, t_f, a_f, min_w = kkey
                specs.append(
                    KernelRunSpec(
                        spec_id=f"s2_{reg}_2022H2_s{seed}_{kid}",
                        timeline=tl22,
                        sim_start_unix=s22,
                        eval_end_unix=e22,
                        lgb_params=lp,
                        seed=seed,
                        mode="weighted",
                        cadence_to_name={cad: f"{reg}_2022H2_s{seed}_{cname}" for cad, cname in cmap.items()},
                        window_long_days=w_long,
                        tau_slow_days=t_s,
                        tau_fast_days=t_f,
                        alpha_fast=a_f,
                        min_weight=min_w,
                    )
                )

    return specs, det_reg


def _render_markdown(results: dict[str, Any]) -> str:
    sel = results["stage1_selection"]
    sha = results["selection_frozen_sha256"]
    sw_name = sel["SW_Winner"]["name"]
    roll_name = sel["Roll_Winner"]["name"]
    r1_name = sel["R1_Winner"]["name"]

    lines = [
        "# 路线 1 双制度开发与叠加验证结果：双窗加权滚动 LightGBM + 路线 2（`LS-ACI`）",
        "",
        f"**选型冻结 SHA256：** `{sha}`（仅在 `2020` + `2022H1` 选型并落盘后再解锁 Stage 2）。  ",
        "**测试集接触：** 零（全流程通过 `assert_no_test_split_path` 强制拦截 `2023–2024` 测试路径，`fair_baselines_test_ledger.json` 未修改）。",
        "",
        "## 0. Stage 0 对齐自检（`FairHPO-Static-LGBM` `2022H2`，`6,099` 起点完全对齐）",
    ]
    s0 = results["stage0_fair_hpo_static_lgbm"]
    for cname in ("Identity", "R28", "LS-CQR", "LS-ACI"):
        m = s0[cname]["macro"]
        sd = s0[cname]["macro_sd"]
        byr = s0[cname]["by_region_qs"]
        lines.append(
            f"- `FairHPO-Static-LGBM + {cname}`：QS **`{m['qs_mean']:.2f} ± {sd['qs_std']:.2f}`**，"
            f"MAE `{m['mae_mean']:.2f} ± {sd['mae_std']:.2f}`，80%/90% 覆盖 `{m['cov80_mean']*100:.1f}% / {m['cov90_mean']*100:.1f}%`"
            f"（NSW1 `{byr['NSW1']:.2f}` / QLD1 `{byr['QLD1']:.2f}` / TAS1 `{byr['TAS1']:.2f}`）"
        )

    lines += [
        "",
        "## 1. Stage 1 选型折结果（`2020` 常态 + `2022H1` 危机，`seed=2026`，三地区宏平均）",
        "| 模型 | `2020` 宏 QS | `2020` MAE | `2022H1` 宏 QS | `2022H1` MAE | 目标 `J` | 最大覆盖偏差恶化 | 可行 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    b_sel = sel["baseline_selection"]
    lines.append(
        f"| `B_lgbm` (static uniform) | {b_sel['2020']['qs']:.4f} | {b_sel['2020']['mae']:.2f} | "
        f"{b_sel['2022H1']['qs']:.4f} | {b_sel['2022H1']['mae']:.2f} | 1.0000 | +0.00% | 基线 |"
    )
    for rec in sel["all_candidates"]:
        lines.append(
            f"| `{rec['name']}` | {rec['macro_qs_2020']:.4f} | {rec['macro_mae_2020']:.2f} | "
            f"{rec['macro_qs_2022H1']:.4f} | {rec['macro_mae_2022H1']:.2f} | {rec['objective']:.4f} | "
            f"{rec['max_cov_worsen']*100:+.2f}% | {'YES' if rec['feasible'] else 'NO'} |"
        )
    lines += [
        "",
        f"- **冻结胜出者**：`SW-Winner = {sw_name}`（strict={sel['SW_Winner']['strict_feasible']}），"
        f"`Roll-Winner = {roll_name}`（strict={sel['Roll_Winner']['strict_feasible']}），"
        f"**`R1-Winner = {r1_name}`**（strict={sel['R1_Winner']['strict_feasible']}）。",
        "",
        "## 2. Stage 2 `2021` 常态安全折（`seed=2026`，因子矩阵：底座 × 校准）",
        "| 底座模型 | 校准器 | 宏 QS | 宏 MAE | 宏 RMSE | 80% / 90% 覆盖率 | NSW1 QS | QLD1 QS | TAS1 QS |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, cal_dict in results["stage2_2021"].items():
        for c_name in ("Identity", "R28", "LS-CQR", "LS-ACI"):
            row = cal_dict[c_name]
            m, r = row["macro"], row["by_region"]
            lines.append(
                f"| `{m_name}` | `{c_name}` | {m['qs']:.4f} | {m['mae']:.2f} | {m['rmse']:.2f} | "
                f"{m['cov80']*100:.2f}% / {m['cov90']*100:.2f}% | {r['NSW1']['qs']:.2f} | {r['QLD1']['qs']:.2f} | {r['TAS1']['qs']:.2f} |"
            )

    lines += [
        "",
        "## 3. Stage 2 `2022H2` 危机漂移折与叠加净增益（3 种子 `[2026, 2027, 2028]` 均值 ± SD）",
        "> 注：`NSW1` 冻结超参数为 `subsample=1.0, colsample_bytree=1.0`（跨种子 100% 确定性一致）；`QLD1` 与 `TAS1` 实跑全部 3 种子。",
        "",
        "| 底座模型 | 校准器 | 宏 QS ± SD | 宏 MAE ± SD | 80% / 90% 覆盖率 | NSW1 QS | QLD1 QS | TAS1 QS |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, cal_dict in results["stage2_2022H2"].items():
        for c_name in ("Identity", "R28", "LS-CQR", "LS-ACI"):
            row = cal_dict[c_name]
            m, sd, byr = row["macro"], row["macro_sd"], row["by_region_qs"]
            lines.append(
                f"| `{m_name}` | `{c_name}` | {m['qs_mean']:.4f} ± {sd['qs_std']:.2f} | "
                f"{m['mae_mean']:.2f} ± {sd['mae_std']:.2f} | {m['cov80_mean']*100:.2f}% / {m['cov90_mean']*100:.2f}% | "
                f"{byr['NSW1']:.2f} | {byr['QLD1']:.2f} | {byr['TAS1']:.2f} |"
            )

    lines += [
        "",
        "## 4. 门槛判定与 7 天成对块自助法 95% CI（`B=2000, seed=2026`）",
        "### 4.1 成对对比明细",
        "| 评估折 | 对比项 | ΔQS [95% CI] | ΔMAE [95% CI] |",
        "|---|---|---|---|",
    ]
    for cid, boot in results["bootstrap_comparisons"].items():
        q = boot["qs_diff"]
        ma = boot["mae_diff"]
        lines.append(
            f"| `{boot['fold']}` | `{cid}` | {q['mean_diff']:+.4f} [{q['ci_low']:+.4f}, {q['ci_high']:+.4f}] | "
            f"{ma['mean_diff']:+.4f} [{ma['ci_low']:+.4f}, {ma['ci_high']:+.4f}] |"
        )

    lines += ["", "### 4.2 门槛汇总"]
    for gname, gval in results["gates"].items():
        lines.append(f"- **`{gname}`**: `{json.dumps(gval, ensure_ascii=False)}`")

    lines += [
        "",
        "## 5. 与前期公平基线及路线 2 跨底座参照（`2022H2`，同 3 种子同口径）",
        "- `TimeXer`（开发期未校准 SOTA）：`34.16`",
        "- `PatchTST`（base → `+ LS-CQR`）：`34.38 ± 0.42` → `33.27 ± 0.51`",
        "- `DLinear`（base → `+ LS-ACI`）：`36.57 ± 0.43` → `32.67 ± 0.30`",
        "- `FairHPO-Static-LGBM`（base → `+ LS-ACI`）："
        f"`{s0['Identity']['macro']['qs_mean']:.2f}` → `{s0['LS-ACI']['macro']['qs_mean']:.2f}`",
    ]
    for m_name in results["stage2_2022H2"]:
        if m_name in ("B_lgbm", sw_name, roll_name, r1_name):
            b_m = results["stage2_2022H2"][m_name]["Identity"]["macro"]["qs_mean"]
            a_m = results["stage2_2022H2"][m_name]["LS-ACI"]["macro"]["qs_mean"]
            lines.append(f"- `{m_name}`（base → `+ LS-ACI`）：`{b_m:.2f}` → **`{a_m:.2f}`**")
    return "\n".join(lines) + "\n"


def _write_markdown_report(results: dict[str, Any]) -> None:
    assert_no_test_split_path(RESULT_MD_PATH)
    RESULT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESULT_MD_PATH.with_suffix(".md.tmp")
    tmp.write_text(_render_markdown(results))
    tmp.replace(RESULT_MD_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage0-only", action="store_true", help="Only build caches & run Stage 0 sanity check.")
    parser.add_argument("--render-only", action="store_true", help="Re-render markdown from existing results.json.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        res_path = OUT_DIR / "results.json"
        if not res_path.is_file():
            raise FileNotFoundError(f"Missing {res_path}")
        results = json.loads(res_path.read_text())
        _write_markdown_report(results)
        print(f"Re-rendered {RESULT_MD_PATH} from {res_path}", flush=True)
        return

    t_start = time.monotonic()
    assert_no_test_split_path(CONFIG_PATH)
    assert_no_test_split_path(ROUTE2_FROZEN_PATH)
    route2_frozen = json.loads(ROUTE2_FROZEN_PATH.read_text())
    cqr_params = dict(route2_frozen["ls_cqr"]["winner_params"])
    aci_params = dict(route2_frozen["ls_aci"]["winner_params"])

    lgb_params_by_reg, fair_hpo_2022h2 = _load_fair_hpo_lgbm_params_and_2022h2()
    print("[Cache] Building/loading pre-2023 memmap caches for NSW1/QLD1/TAS1...", flush=True)
    timelines = build_pre2023_timelines(
        CONFIG_PATH,
        OUT_DIR / "cache",
        regions=REGIONS,
        fair_dev_root=FAIR_DEV_ROOT,
    )
    stage0 = _stage0_sanity_and_cache_check(cqr_params, aci_params, fair_hpo_2022h2, timelines)
    if args.stage0_only:
        print(f"[Stage0-only complete in {time.monotonic() - t_start:.1f}s]", flush=True)
        return

    pool = create_spawn_pool(n_workers=args.workers, threads_per_worker=args.threads_per_worker)
    rcache: dict[tuple[Any, ...], list[int]] = {}
    try:
        # ---- Stage 1: 2020 + 2022H1 (seed=2026) ----
        s1_specs = _build_stage1_specs(timelines, lgb_params_by_reg)
        s1_preds = run_batched_kernel_specs(
            s1_specs,
            preds_dir=OUT_DIR / "preds" / "stage1",
            val_days=42,
            max_rounds=550,
            min_rounds=60,
            interval=20,
            patience=60,
            n_workers=args.workers,
            threads_per_worker=args.threads_per_worker,
            pool=pool,
            rounds_cache=rcache,
            log_prefix="[Stage1]",
        )
        s1_metrics = _evaluate_stage1(s1_preds, timelines)
        selection = _select_stage1_winners(s1_metrics)
        sel_text = json.dumps(selection, indent=2, allow_nan=False) + "\n"
        sel_sha = hashlib.sha256(sel_text.encode("utf-8")).hexdigest()
        _atomic_write_json(OUT_DIR / "selection_frozen.json", selection)
        _atomic_write_json(DOCS_FROZEN_PATH, selection)

        sw_name = selection["SW_Winner"]["name"]
        roll_name = selection["Roll_Winner"]["name"]
        r1_name = selection["R1_Winner"]["name"]
        print(
            f"[Stage 1 Frozen sha={sel_sha[:12]}] SW-Winner={sw_name} "
            f"Roll-Winner={roll_name} R1-Winner={r1_name}",
            flush=True,
        )

        # ---- Stage 2: Held-out 2021 (seed=2026) & 2022H2 (3 seeds) + Route 2 Stacking ----
        selected_models = list(dict.fromkeys(["B_lgbm", sw_name, roll_name, r1_name]))
        s2_specs, det_reg = _build_stage2_specs(timelines, lgb_params_by_reg, selected_models)
        s2_preds = run_batched_kernel_specs(
            s2_specs,
            preds_dir=OUT_DIR / "preds" / "stage2",
            val_days=42,
            max_rounds=550,
            min_rounds=60,
            interval=20,
            patience=60,
            n_workers=args.workers,
            threads_per_worker=args.threads_per_worker,
            pool=pool,
            rounds_cache=rcache,
            log_prefix="[Stage2]",
        )
    finally:
        pool.close()
        pool.join()

    # Score Stage 2 2021 (seed=2026)
    cal_names = ("Identity", "R28", "LS-CQR", "LS-ACI")
    stage2_2021: dict[str, dict[str, Any]] = {m: {c: {"by_region": {}} for c in cal_names} for m in selected_models}
    loss_2021: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {
        m: {c: {} for c in cal_names} for m in selected_models
    }
    orig_2021: dict[str, np.ndarray] = {}

    for reg in REGIONS:
        f_start, f_end = timelines[reg]["t_2015_2021"].fold_bounds["2021"]
        for m in selected_models:
            raw = s2_preds[f"{reg}_2021_s2026_{m}"]
            mask = (raw["origin_unix"] >= f_start) & (raw["origin_unix"] < f_end)
            orig_2021[reg] = raw["origin_unix"][mask]
            cal_map = _apply_calibrators(
                raw["quantiles"], raw["actual"], raw["origin_unix"], cqr_params=cqr_params, aci_params=aci_params
            )
            for cname in cal_names:
                q_sl = cal_map[cname][mask]
                a_sl = raw["actual"][mask]
                stage2_2021[m][cname]["by_region"][reg] = _score_slice(
                    q_sl, a_sl, orig_2021[reg], region=reg, tag=f"{m}_{cname}_2021"
                )
                loss_2021[m][cname][reg] = _per_origin_losses(q_sl, a_sl)

    for m in selected_models:
        for cname in cal_names:
            by_r = stage2_2021[m][cname]["by_region"]
            stage2_2021[m][cname]["macro"] = {
                k: float(np.mean([by_r[r][k] for r in REGIONS]))
                for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")
            }

    # Score Stage 2 2022H2 (3 seeds)
    stage2_2022h2: dict[str, dict[str, Any]] = {}
    loss_2022h2_all: dict[str, dict[str, dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]]] = {
        "FairHPO-Static-LGBM": stage0["loss_rows"]
    }
    stage2_2022h2["FairHPO-Static-LGBM"] = stage0["summary"]

    orig_2022h2: dict[str, np.ndarray] = {}
    for m in selected_models:
        loss_2022h2_all[m] = {c: {r: {} for r in REGIONS} for c in cal_names}
        by_reg_seed: dict[str, dict[str, list[dict[str, float]]]] = {c: {r: [] for r in REGIONS} for c in cal_names}

        for reg in REGIONS:
            f_start, f_end = timelines[reg]["t_2015_2022"].fold_bounds["2022H2"]
            for seed in SEEDS:
                src_seed = 2026 if det_reg[reg] else seed
                raw = s2_preds[f"{reg}_2022H2_s{src_seed}_{m}"]
                mask = (raw["origin_unix"] >= f_start) & (raw["origin_unix"] < f_end)
                orig_2022h2[reg] = raw["origin_unix"][mask]
                cal_map = _apply_calibrators(
                    raw["quantiles"], raw["actual"], raw["origin_unix"], cqr_params=cqr_params, aci_params=aci_params
                )
                for cname in cal_names:
                    q_sl = cal_map[cname][mask]
                    a_sl = raw["actual"][mask]
                    by_reg_seed[cname][reg].append(
                        _score_slice(q_sl, a_sl, orig_2022h2[reg], region=reg, tag=f"{m}_{cname}_22h2_s{seed}")
                    )
                    loss_2022h2_all[m][cname][reg][seed] = _per_origin_losses(q_sl, a_sl)

        stage2_2022h2[m] = {}
        for cname in cal_names:
            per_seed_macro = []
            for s_idx in range(len(SEEDS)):
                per_seed_macro.append(
                    {
                        k: float(np.mean([by_reg_seed[cname][r][s_idx][k] for r in REGIONS]))
                        for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")
                    }
                )
            stage2_2022h2[m][cname] = {
                "macro": {f"{k}_mean": float(np.mean([pm[k] for pm in per_seed_macro])) for k in per_seed_macro[0]},
                "macro_sd": {
                    f"{k}_std": float(np.std([pm[k] for pm in per_seed_macro], ddof=1)) for k in ("qs", "mae")
                },
                "by_region_qs": {
                    r: float(np.mean([by_reg_seed[cname][r][s_idx]["qs"] for s_idx in range(len(SEEDS))])) for r in REGIONS
                },
                "by_region_cov": {
                    r: {
                        "cov80": float(np.mean([by_reg_seed[cname][r][s_idx]["cov80"] for s_idx in range(len(SEEDS))])),
                        "cov90": float(np.mean([by_reg_seed[cname][r][s_idx]["cov90"] for s_idx in range(len(SEEDS))])),
                    }
                    for r in REGIONS
                },
            }

    # Bootstrap comparisons (3-seed mean per-origin losses on 2022H2, seed-2026 on 2021)
    def _mean_3seed_losses(model: str, cal: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        qs_d, mae_d = {}, {}
        for r in REGIONS:
            qs_d[r] = np.mean([loss_2022h2_all[model][cal][r][s][0] for s in SEEDS], axis=0)
            mae_d[r] = np.mean([loss_2022h2_all[model][cal][r][s][1] for s in SEEDS], axis=0)
        return qs_d, mae_d

    boot_pairs_22 = [
        (f"{r1_name}+Identity_vs_B_lgbm+Identity", (r1_name, "Identity"), ("B_lgbm", "Identity")),
        (f"{r1_name}+LS-ACI_vs_FairHPO-Static+LS-ACI", (r1_name, "LS-ACI"), ("FairHPO-Static-LGBM", "LS-ACI")),
        (f"{r1_name}+LS-ACI_vs_B_lgbm+LS-ACI", (r1_name, "LS-ACI"), ("B_lgbm", "LS-ACI")),
        (f"{r1_name}+LS-ACI_vs_{r1_name}+Identity", (r1_name, "LS-ACI"), (r1_name, "Identity")),
    ]
    if roll_name != r1_name:
        boot_pairs_22.extend(
            [
                (f"{roll_name}+Identity_vs_B_lgbm+Identity", (roll_name, "Identity"), ("B_lgbm", "Identity")),
                (f"{roll_name}+LS-ACI_vs_FairHPO-Static+LS-ACI", (roll_name, "LS-ACI"), ("FairHPO-Static-LGBM", "LS-ACI")),
                (f"{roll_name}+LS-ACI_vs_B_lgbm+LS-ACI", (roll_name, "LS-ACI"), ("B_lgbm", "LS-ACI")),
            ]
        )

    boot_comps: dict[str, Any] = {}
    for cid, (cm, cc), (rm, rc) in boot_pairs_22:
        c_qs, c_mae = _mean_3seed_losses(cm, cc)
        r_qs, r_mae = _mean_3seed_losses(rm, rc)
        boot_comps[cid] = {
            "fold": "2022H2",
            "qs_diff": paired_block_bootstrap_ci(c_qs, r_qs, orig_2022h2, block_days=7, n_boot=2000, seed=2026),
            "mae_diff": paired_block_bootstrap_ci(c_mae, r_mae, orig_2022h2, block_days=7, n_boot=2000, seed=2026),
        }

    # Also 2021 calm comparison for R1-Winner + LS-ACI vs B_lgbm + LS-ACI
    for cid, (cm, cc), (rm, rc) in (
        (f"2021_{r1_name}+Identity_vs_B_lgbm+Identity", (r1_name, "Identity"), ("B_lgbm", "Identity")),
        (f"2021_{r1_name}+LS-ACI_vs_B_lgbm+LS-ACI", (r1_name, "LS-ACI"), ("B_lgbm", "LS-ACI")),
    ):
        c_qs = {r: loss_2021[cm][cc][r][0] for r in REGIONS}
        c_mae = {r: loss_2021[cm][cc][r][1] for r in REGIONS}
        r_qs = {r: loss_2021[rm][rc][r][0] for r in REGIONS}
        r_mae = {r: loss_2021[rm][rc][r][1] for r in REGIONS}
        boot_comps[cid] = {
            "fold": "2021",
            "qs_diff": paired_block_bootstrap_ci(c_qs, r_qs, orig_2021, block_days=7, n_boot=2000, seed=2026),
            "mae_diff": paired_block_bootstrap_ci(c_mae, r_mae, orig_2021, block_days=7, n_boot=2000, seed=2026),
        }

    # Gate checks
    def _eval_gates_for_arm(model: str, cal: str) -> dict[str, Any]:
        b21 = stage2_2021["B_lgbm"]["Identity"]
        m21 = stage2_2021[model][cal]
        b22 = stage2_2022h2["B_lgbm"]["Identity"]
        m22 = stage2_2022h2[model][cal]

        b_qs_3, b_mae_3 = _mean_3seed_losses("B_lgbm", "Identity")
        m_qs_3, m_mae_3 = _mean_3seed_losses(model, cal)
        b_vs_base = paired_block_bootstrap_ci(m_qs_3, b_qs_3, orig_2022h2, block_days=7, n_boot=2000, seed=2026)
        b_mae_vs_base = paired_block_bootstrap_ci(m_mae_3, b_mae_3, orig_2022h2, block_days=7, n_boot=2000, seed=2026)

        g1 = (
            m22["macro"]["qs_mean"] < b22["macro"]["qs_mean"]
            and m22["macro"]["mae_mean"] < b22["macro"]["mae_mean"]
            and b_vs_base["ci_high"] < 0.0
            and b_mae_vs_base["ci_high"] < 0.0
        )
        max_reg_21 = max(m21["by_region"][r]["qs"] / b21["by_region"][r]["qs"] for r in REGIONS)
        g2 = (
            m21["macro"]["qs"] <= 1.005 * b21["macro"]["qs"]
            and m21["macro"]["mae"] <= 1.005 * b21["macro"]["mae"]
            and max_reg_21 <= 1.010
        )
        w21 = _max_cov_worsen(m21["by_region"], b21["by_region"])
        w22 = _max_cov_worsen(m22["by_region_cov"], b22["by_region_cov"])
        g3 = (w21 <= 0.010) and (w22 <= 0.010)
        return {
            "G1_2022H2_vs_B_lgbm": bool(g1),
            "G2_2021_calm_safety": bool(g2),
            "G3_coverage_preservation": bool(g3),
            "ALL_PASS": bool(g1 and g2 and g3),
            "max_reg_2021_qs_ratio": float(max_reg_21),
            "max_cov_worsen_2021": float(w21),
            "max_cov_worsen_2022H2": float(w22),
            "2022H2_dQS_ci_high": float(b_vs_base["ci_high"]),
            "2022H2_dMAE_ci_high": float(b_mae_vs_base["ci_high"]),
        }

    gates: dict[str, Any] = {
        f"Standalone_{r1_name}": _eval_gates_for_arm(r1_name, "Identity"),
    }
    if roll_name != r1_name:
        gates[f"Standalone_{roll_name}"] = _eval_gates_for_arm(roll_name, "Identity")

    for target_m in list(dict.fromkeys([r1_name, roll_name])):
        stack_base = _eval_gates_for_arm(target_m, "LS-ACI")
        stack_qs22 = stage2_2022h2[target_m]["LS-ACI"]["macro"]["qs_mean"]
        fair_aci_qs22 = stage2_2022h2["FairHPO-Static-LGBM"]["LS-ACI"]["macro"]["qs_mean"]
        b_aci_qs22 = stage2_2022h2["B_lgbm"]["LS-ACI"]["macro"]["qs_mean"]
        stack_qs21 = stage2_2021[target_m]["LS-ACI"]["macro"]["qs"]
        b_aci_qs21 = stage2_2021["B_lgbm"]["LS-ACI"]["macro"]["qs"]

        s_g1 = (stack_qs22 < fair_aci_qs22) and (stack_qs22 < b_aci_qs22)
        s_g2 = (stack_qs21 <= 1.005 * b_aci_qs21) and stack_base["G2_2021_calm_safety"]
        s_g3 = stack_base["G3_coverage_preservation"]
        gates[f"Stacked_{target_m}+LS-ACI"] = {
            **stack_base,
            "S-G1_net_gain_2022H2": bool(s_g1),
            "S-G2_calm_stack_safety_2021": bool(s_g2),
            "S-G3_coverage_preservation": bool(s_g3),
            "STACK_ALL_PASS": bool(s_g1 and s_g2 and s_g3),
            "qs22_stack": float(stack_qs22),
            "qs22_fair_static_aci": float(fair_aci_qs22),
            "qs22_b_lgbm_aci": float(b_aci_qs22),
            "qs21_stack": float(stack_qs21),
            "qs21_b_lgbm_aci": float(b_aci_qs21),
        }

    results = {
        "protocol": "route1-dev-v1",
        "selection_frozen_sha256": sel_sha,
        "route2_frozen_params": {"ls_cqr": cqr_params, "ls_aci": aci_params},
        "deterministic_nsw1": det_reg,
        "stage0_fair_hpo_static_lgbm": stage0["summary"],
        "stage1_selection": selection,
        "stage2_2021": stage2_2021,
        "stage2_2022H2": stage2_2022h2,
        "bootstrap_comparisons": boot_comps,
        "gates": gates,
        "elapsed_seconds": time.monotonic() - t_start,
    }
    _atomic_write_json(OUT_DIR / "results.json", results)
    _write_markdown_report(results)
    print(f"[DONE] Route 1 validation finished in {(time.monotonic() - t_start)/60.0:.1f} min -> {RESULT_MD_PATH}", flush=True)


if __name__ == "__main__":
    main()
