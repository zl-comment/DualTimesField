"""Run Route 2 pre-registered pre-2023 dual-regime validation (OOF + fair-baselines-v1 dev).

Strictly pre-2023: never touches outputs/fair_hpo_v3_test or any 2023-2024 test split.
Writes outputs/drift_adaptation/route2_dev_20261204/ and docs/research/route2_asymmetric_aci_result_20261204.md.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from forecasting.aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions
from forecasting.drift_adaptation import (
    assert_no_test_split_path,
    calibrate_trajectory_identity,
    calibrate_trajectory_ls_aci,
    calibrate_trajectory_ls_cqr,
    calibrate_trajectory_r28,
    paired_block_bootstrap_ci,
)

REGIONS = ("NSW1", "QLD1", "TAS1")
SEEDS = (2026, 2027, 2028)
OOF_ROOT = Path("outputs/forecasting/v5_joint_history_20261019_full_r1/oof")
FAIR_DEV_ROOT = Path("outputs/fair_hpo_v3")
OUT_DIR = Path("outputs/drift_adaptation/route2_dev_20261204")
DOC_PATH = Path("docs/research/route2_asymmetric_aci_result_20261204.md")
OOF_FOLDS = ("2019", "2020", "2021", "2022", "2022H2")

CQR_GRID = [
    {"w_loc": w_loc, "beta_loc": b_loc, "c_loc": 40.0, "w_scale": 56, "lambda_scale": lam}
    for w_loc, b_loc, lam in itertools.product((14, 28), (0.75, 1.0), (0.35, 0.65, 1.0))
]
ACI_GRID = [
    {"w_loc": w_loc, "beta_loc": b_loc, "c_loc": 40.0, "eta": eta, "rho": 0.001}
    for w_loc, b_loc, eta in itertools.product((14, 28), (0.75, 1.0), (0.03, 0.06, 0.12))
]


def _score_slice(quantiles: np.ndarray, actual: np.ndarray, origin_unix: np.ndarray, *, region: str, tag: str) -> dict[str, float]:
    q = np.sort(np.asarray(quantiles, dtype=np.float64), axis=-1)
    a = np.asarray(actual, dtype=np.float64)
    o = np.asarray(origin_unix, dtype=np.int64)
    tt = o[:, None] + np.arange(q.shape[1], dtype=np.int64) * 3600
    art = make_prediction_artifact(
        actual=a,
        origin_unix=o,
        target_time_unix=tt,
        quantiles=q,
        point=q[..., 2],
        quantile_levels=QUANTILE_LEVELS,
        metadata={
            "protocol_id": "route2-dev-v1",
            "split": "dev",
            "region": region,
            "seed": 2026,
            "source": tag,
            "input_hash": tag,
            "sample_hash": tag,
            "preprocessing_hash": "oof",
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


def _per_origin_losses(quantiles: np.ndarray, actual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.sort(np.asarray(quantiles, dtype=np.float64), axis=-1)
    a = np.asarray(actual, dtype=np.float64)
    levels = np.asarray(QUANTILE_LEVELS, dtype=np.float64)
    err = a[..., None] - q
    pb = 2.0 * np.maximum(levels * err, (levels - 1.0) * err)
    qs_row = np.mean(pb, axis=(1, 2))
    mae_row = np.mean(np.abs(q[..., 2] - a), axis=1)
    return qs_row, mae_row


def _load_oof_streams() -> dict[str, dict[str, Any]]:
    streams: dict[str, dict[str, Any]] = {}
    for reg in REGIONS:
        q_parts, a_parts, o_parts = [], [], []
        slices: dict[str, slice] = {}
        cursor = 0
        for fold in OOF_FOLDS:
            p = OOF_ROOT / reg / fold / "bundle.npz"
            assert_no_test_split_path(p)
            if not p.is_file():
                raise FileNotFoundError(f"Missing required OOF bundle: {p}")
            with np.load(p) as z:
                n = len(z["origin"])
                q_parts.append(z["baseline"].astype(np.float64))
                a_parts.append(z["actual"].astype(np.float64))
                o_parts.append(z["origin"].astype(np.int64))
                slices[fold] = slice(cursor, cursor + n)
                cursor += n
        orig = np.concatenate(o_parts, axis=0)
        if not np.all(np.diff(orig) > 0):
            raise ValueError(f"Non-monotonic OOF origins for {reg}")
        streams[reg] = {
            "base_q": np.concatenate(q_parts, axis=0),
            "actual": np.concatenate(a_parts, axis=0),
            "origin": orig,
            "slices": slices,
        }
    return streams


def _eval_fold_metrics(pred_by_reg: dict[str, np.ndarray], streams: dict[str, dict[str, Any]], fold: str, tag: str) -> dict[str, Any]:
    by_reg = {}
    for reg in REGIONS:
        sl = streams[reg]["slices"][fold]
        by_reg[reg] = _score_slice(
            pred_by_reg[reg][sl],
            streams[reg]["actual"][sl],
            streams[reg]["origin"][sl],
            region=reg,
            tag=f"{tag}_{fold}",
        )
    macro = {
        k: float(np.mean([by_reg[r][k] for r in REGIONS]))
        for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")
    }
    return {"macro": macro, "by_region": by_reg}


def _max_cov_worsen(cand_by_reg: dict[str, dict[str, float]], base_by_reg: dict[str, dict[str, float]]) -> float:
    worst = -1e9
    for reg in REGIONS:
        for key, nom in (("cov80", 0.80), ("cov90", 0.90)):
            worsen = abs(cand_by_reg[reg][key] - nom) - abs(base_by_reg[reg][key] - nom)
            worst = max(worst, float(worsen))
    return worst


def main() -> None:
    started = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    streams = _load_oof_streams()

    # ---- Sanity Check 0: B & R28 on 2022H2 ----
    pred_b = {r: calibrate_trajectory_identity(streams[r]["base_q"], streams[r]["actual"], streams[r]["origin"]) for r in REGIONS}
    pred_r28 = {r: calibrate_trajectory_r28(streams[r]["base_q"], streams[r]["actual"], streams[r]["origin"]) for r in REGIONS}
    b_sel = {f: _eval_fold_metrics(pred_b, streams, f, "B") for f in ("2020", "2022")}
    r28_22h2 = _eval_fold_metrics(pred_r28, streams, "2022H2", "R28")
    b_22h2 = _eval_fold_metrics(pred_b, streams, "2022H2", "B")

    assert abs(b_22h2["macro"]["mae"] - 68.396767) < 1e-3, f"Sanity Check 0 B MAE mismatch: {b_22h2['macro']['mae']}"
    assert abs(b_22h2["macro"]["qs"] - 39.064593) < 1e-3, f"Sanity Check 0 B QS mismatch: {b_22h2['macro']['qs']}"
    assert abs(r28_22h2["macro"]["mae"] - 60.178839) < 1e-3, f"Sanity Check 0 R28 MAE mismatch: {r28_22h2['macro']['mae']}"
    assert abs(r28_22h2["macro"]["qs"] - 36.182473) < 1e-3, f"Sanity Check 0 R28 QS mismatch: {r28_22h2['macro']['qs']}"
    print(
        f"[Sanity Check 0 OK] 2022H2 B=({b_22h2['macro']['mae']:.4f}, {b_22h2['macro']['qs']:.4f}) "
        f"R28=({r28_22h2['macro']['mae']:.4f}, {r28_22h2['macro']['qs']:.4f})",
        flush=True,
    )

    # ---- Stage 1: Selection strictly on 2020 + 2022 (2022H1) ----
    def run_selection_grid(family: str, grid: list[dict[str, Any]]) -> dict[str, Any]:
        candidates = []
        for idx, params in enumerate(grid):
            preds = {}
            for r in REGIONS:
                if family == "ls_cqr":
                    preds[r], _ = calibrate_trajectory_ls_cqr(streams[r]["base_q"], streams[r]["actual"], streams[r]["origin"], **params)
                else:
                    preds[r], _ = calibrate_trajectory_ls_aci(streams[r]["base_q"], streams[r]["actual"], streams[r]["origin"], **params)
            m20 = _eval_fold_metrics(preds, streams, "2020", family)
            m22 = _eval_fold_metrics(preds, streams, "2022", family)
            ratio_20 = m20["macro"]["qs"] / b_sel["2020"]["macro"]["qs"]
            ratio_22 = m22["macro"]["qs"] / b_sel["2022"]["macro"]["qs"]
            worsen_20 = _max_cov_worsen(m20["by_region"], b_sel["2020"]["by_region"])
            worsen_22 = _max_cov_worsen(m22["by_region"], b_sel["2022"]["by_region"])
            max_worsen = max(worsen_20, worsen_22)
            feasible = (ratio_20 <= 1.005) and (max_worsen <= 0.01)
            obj = 0.5 * ratio_20 + 0.5 * ratio_22
            candidates.append({
                "idx": idx,
                "params": params,
                "fold_2020": m20,
                "fold_2022H1": m22,
                "ratio_2020": ratio_20,
                "ratio_2022H1": ratio_22,
                "max_cov_worsen": max_worsen,
                "feasible": feasible,
                "objective": obj,
            })
        feas = [c for c in candidates if c["feasible"]]
        if feas:
            winner = min(feas, key=lambda c: (c["objective"], c["idx"]))
        else:
            winner = min(candidates, key=lambda c: (max(0.0, c["max_cov_worsen"] - 0.01), max(0.0, c["ratio_2020"] - 1.005), c["objective"], c["idx"]))
        return {
            "family": family,
            "strict_selection_feasible": bool(feas),
            "feasible_count": len(feas),
            "winner_idx": winner["idx"],
            "winner_params": winner["params"],
            "winner_selection_metrics": {
                "ratio_2020": winner["ratio_2020"],
                "ratio_2022H1": winner["ratio_2022H1"],
                "max_cov_worsen": winner["max_cov_worsen"],
                "objective": winner["objective"],
                "macro_2020_qs": winner["fold_2020"]["macro"]["qs"],
                "macro_2022H1_qs": winner["fold_2022H1"]["macro"]["qs"],
            },
            "all_candidates": candidates,
        }

    sel_cqr = run_selection_grid("ls_cqr", CQR_GRID)
    sel_aci = run_selection_grid("ls_aci", ACI_GRID)
    sel_payload = {
        "protocol": "route2-dev-v1",
        "selection_folds": ["2020", "2022"],
        "baseline_selection": b_sel,
        "ls_cqr": sel_cqr,
        "ls_aci": sel_aci,
    }
    sel_path = OUT_DIR / "selection_frozen.json"
    sel_bytes = (json.dumps(sel_payload, indent=2) + "\n").encode()
    sel_path.write_bytes(sel_bytes)
    sel_sha = hashlib.sha256(sel_bytes).hexdigest()
    print(
        f"[Stage 1 Frozen sha={sel_sha[:12]}] "
        f"ls_cqr={sel_cqr['winner_params']} (feasible={sel_cqr['feasible_count']}/12) | "
        f"ls_aci={sel_aci['winner_params']} (feasible={sel_aci['feasible_count']}/12)",
        flush=True,
    )

    # ---- Stage 2: Held-out confirmation on 2021 + 2022H2 ----
    pred_cqr = {
        r: calibrate_trajectory_ls_cqr(streams[r]["base_q"], streams[r]["actual"], streams[r]["origin"], **sel_cqr["winner_params"])[0]
        for r in REGIONS
    }
    pred_aci = {
        r: calibrate_trajectory_ls_aci(streams[r]["base_q"], streams[r]["actual"], streams[r]["origin"], **sel_aci["winner_params"])[0]
        for r in REGIONS
    }
    arms = {"B": pred_b, "R28": pred_r28, "LS-CQR": pred_cqr, "LS-ACI": pred_aci}
    stage2 = {}
    for fold in ("2021", "2022H2"):
        stage2[fold] = {name: _eval_fold_metrics(pred_map, streams, fold, name) for name, pred_map in arms.items()}

    # Bootstrap CIs on 2022H2 vs B
    boot_22h2 = {}
    ref_qs_22h2, ref_mae_22h2, orig_22h2 = {}, {}, {}
    for r in REGIONS:
        sl = streams[r]["slices"]["2022H2"]
        ref_qs_22h2[r], ref_mae_22h2[r] = _per_origin_losses(pred_b[r][sl], streams[r]["actual"][sl])
        orig_22h2[r] = streams[r]["origin"][sl]
    for name in ("R28", "LS-CQR", "LS-ACI"):
        c_qs, c_mae = {}, {}
        for r in REGIONS:
            sl = streams[r]["slices"]["2022H2"]
            c_qs[r], c_mae[r] = _per_origin_losses(arms[name][r][sl], streams[r]["actual"][sl])
        boot_22h2[name] = {
            "qs_diff": paired_block_bootstrap_ci(c_qs, ref_qs_22h2, orig_22h2, block_days=7, n_boot=2000, seed=2026),
            "mae_diff": paired_block_bootstrap_ci(c_mae, ref_mae_22h2, orig_22h2, block_days=7, n_boot=2000, seed=2026),
        }

    # Evaluate Gates G1, G2, G3
    gates = {}
    for name in ("R28", "LS-CQR", "LS-ACI"):
        m21, b21 = stage2["2021"][name], stage2["2021"]["B"]
        m22, b22 = stage2["2022H2"][name], stage2["2022H2"]["B"]
        g1 = (
            m22["macro"]["qs"] < b22["macro"]["qs"]
            and m22["macro"]["mae"] < b22["macro"]["mae"]
            and boot_22h2[name]["qs_diff"]["ci_high"] < 0.0
            and boot_22h2[name]["mae_diff"]["ci_high"] < 0.0
        )
        max_reg_21 = max(m21["by_region"][r]["qs"] / b21["by_region"][r]["qs"] for r in REGIONS)
        g2 = (
            m21["macro"]["qs"] <= 1.005 * b21["macro"]["qs"]
            and m21["macro"]["mae"] <= 1.005 * b21["macro"]["mae"]
            and max_reg_21 <= 1.010
        )
        w21 = _max_cov_worsen(m21["by_region"], b21["by_region"])
        w22 = _max_cov_worsen(m22["by_region"], b22["by_region"])
        g3 = (w21 <= 0.01) and (w22 <= 0.01)
        gates[name] = {
            "G1_2022H2_gain": g1,
            "G2_2021_calm_safety": g2,
            "G3_coverage_calibration": g3,
            "ALL_PASS": g1 and g2 and g3,
            "max_cov_worsen_2021": w21,
            "max_cov_worsen_2022H2": w22,
            "max_reg_qs_ratio_2021": max_reg_21,
        }
        print(f"[Stage 2 Gates] {name}: {gates[name]}", flush=True)

    # ---- Stage 3: Cross-backbone generality on fair-baselines-v1 2022H2 ----
    stage3 = {}
    for backbone in ("lightgbm", "dlinear", "patchtst"):
        arm_seed_macro = {arm: [] for arm in ("base", "R28", "LS-CQR", "LS-ACI")}
        by_reg_seed = {arm: {r: [] for r in REGIONS} for arm in ("base", "R28", "LS-CQR", "LS-ACI")}
        for reg in REGIONS:
            m_dir = FAIR_DEV_ROOT / reg / backbone
            assert_no_test_split_path(m_dir)
            fb = json.loads((m_dir / "frozen_best.json").read_text())
            t_idx, r_idx = int(fb["selected_trial"]), int(fb["selected_hpo_rank"])
            warm_path = m_dir / "trials" / f"trial_{t_idx:02d}.npz"
            assert_no_test_split_path(warm_path)
            with np.load(warm_path) as zw:
                w_q = zw["quantiles"].astype(np.float64)
                w_a = zw["actual"].astype(np.float64)
                w_o = zw["origin_unix"].astype(np.int64)
            n_warm = len(w_o)

            for seed in SEEDS:
                h2_path = m_dir / "topk_2022h2" / f"rank_{r_idx}_trial_{t_idx:02d}" / f"seed{seed}.npz"
                assert_no_test_split_path(h2_path)
                with np.load(h2_path) as zh:
                    h2_q = zh["quantiles"].astype(np.float64)
                    h2_a = zh["actual"].astype(np.float64)
                    h2_o = zh["origin_unix"].astype(np.int64)
                assert int(w_o[-1]) < int(h2_o[0])
                full_q = np.concatenate([w_q, h2_q], axis=0)
                full_a = np.concatenate([w_a, h2_a], axis=0)
                full_o = np.concatenate([w_o, h2_o], axis=0)

                q_base = calibrate_trajectory_identity(full_q, full_a, full_o)[n_warm:]
                q_r28 = calibrate_trajectory_r28(full_q, full_a, full_o)[n_warm:]
                q_cqr, _ = calibrate_trajectory_ls_cqr(full_q, full_a, full_o, **sel_cqr["winner_params"])
                q_aci, _ = calibrate_trajectory_ls_aci(full_q, full_a, full_o, **sel_aci["winner_params"])
                for arm_name, q_arr in (("base", q_base), ("R28", q_r28), ("LS-CQR", q_cqr[n_warm:]), ("LS-ACI", q_aci[n_warm:])):
                    by_reg_seed[arm_name][reg].append(_score_slice(q_arr, h2_a, h2_o, region=reg, tag=f"{backbone}_{arm_name}_s{seed}"))

        bb_summary = {}
        for arm_name in ("base", "R28", "LS-CQR", "LS-ACI"):
            per_seed_macro = []
            for s_idx in range(len(SEEDS)):
                per_seed_macro.append({
                    k: float(np.mean([by_reg_seed[arm_name][r][s_idx][k] for r in REGIONS]))
                    for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")
                })
            bb_summary[arm_name] = {
                "macro": {
                    f"{k}_mean": float(np.mean([pm[k] for pm in per_seed_macro]))
                    for k in ("qs", "mae", "rmse", "cov80", "cov90", "w80", "w90")
                },
                "macro_sd": {
                    f"{k}_std": float(np.std([pm[k] for pm in per_seed_macro], ddof=1))
                    for k in ("qs", "mae")
                },
                "by_region_qs": {
                    r: float(np.mean([by_reg_seed[arm_name][r][s_idx]["qs"] for s_idx in range(len(SEEDS))]))
                    for r in REGIONS
                },
            }
        stage3[backbone] = bb_summary

    results = {
        "protocol": "route2-dev-v1",
        "selection_frozen_sha256": sel_sha,
        "winner_params": {"LS-CQR": sel_cqr["winner_params"], "LS-ACI": sel_aci["winner_params"]},
        "selection_summary": {"ls_cqr": sel_cqr["winner_selection_metrics"], "ls_aci": sel_aci["winner_selection_metrics"],
                              "ls_cqr_feasible": sel_cqr["feasible_count"], "ls_aci_feasible": sel_aci["feasible_count"]},
        "stage2_oof": stage2,
        "stage2_bootstrap_2022H2": boot_22h2,
        "stage2_gates": gates,
        "stage3_fair_backbones_2022H2": stage3,
        "wall_seconds": time.monotonic() - started,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    _write_markdown_report(results)


def _write_markdown_report(results: dict[str, Any]) -> None:
    sel_sha = results["selection_frozen_sha256"]
    sel_cqr = {"feasible_count": results["selection_summary"]["ls_cqr_feasible"], "winner_params": results["winner_params"]["LS-CQR"]}
    sel_aci = {"feasible_count": results["selection_summary"]["ls_aci_feasible"], "winner_params": results["winner_params"]["LS-ACI"]}
    stage2 = results["stage2_oof"]
    boot_22h2 = results["stage2_bootstrap_2022H2"]
    gates = results["stage2_gates"]
    stage3 = results["stage3_fair_backbones_2022H2"]

    # ---- Write concise Chinese report ----
    lines = [
        "# 路线 2 双制度开发验证结果：非对称位置–尺度在线共形校准（`LS-CQR` 与 `LS-ACI`）\n",
        f"**选型冻结哈希：** `{sel_sha}`（Stage 1 仅在 `2020` + `2022H1` 选型并落盘后再解封 Stage 2）。  ",
        "**测试集接触：** 零（全流程通过 `assert_no_test_split_path` 强制拦截 `2023–2024` 测试路径）。\n",
        "## 1. Stage 1 冻结配置（选型折：`2020` + `2022H1`）",
        f"- **`LS-CQR`**（满足全部选型约束 `{sel_cqr['feasible_count']}/12` 组）：`{sel_cqr['winner_params']}`",
        f"- **`LS-ACI`**（满足全部选型约束 `{sel_aci['feasible_count']}/12` 组）：`{sel_aci['winner_params']}`\n",
        "## 2. Stage 2 保留确认折结果（`2021` 常态 + `2022H2` 漂移，三地区宏平均）",
        "| 评估折 | 方法 | 宏 QS | 宏 MAE | 宏 RMSE | 80% 覆盖率 | 90% 覆盖率 | W80 / W90 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in ("2021", "2022H2"):
        for arm in ("B", "R28", "LS-CQR", "LS-ACI"):
            m = stage2[fold][arm]["macro"]
            lines.append(
                f"| `{fold}` | `{arm}` | {m['qs']:.4f} | {m['mae']:.4f} | {m['rmse']:.2f} | "
                f"{m['cov80']*100:.2f}% | {m['cov90']*100:.2f}% | {m['w80']:.1f} / {m['w90']:.1f} |"
            )

    lines += [
        "\n### Stage 2 三重门槛判定（G1 漂移收益 / G2 常态安全 / G3 覆盖率偏差 ≤ 1.0%）",
        "| 方法 | G1 (`2022H2` ΔQS [95% CI]) | G1 (`2022H2` ΔMAE [95% CI]) | G2 (`2021` 最大单区 QS 比) | G3 (`2021`/`2022H2` 最大覆盖偏差恶化) | 总判定 |",
        "|---|---|---|---:|---:|---|",
    ]
    for arm in ("R28", "LS-CQR", "LS-ACI"):
        g = gates[arm]
        bq = boot_22h2[arm]["qs_diff"]
        bm = boot_22h2[arm]["mae_diff"]
        lines.append(
            f"| `{arm}` | {bq['mean_diff']:+.3f} [{bq['ci_low']:+.3f}, {bq['ci_high']:+.3f}] ({'PASS' if g['G1_2022H2_gain'] else 'FAIL'}) | "
            f"{bm['mean_diff']:+.3f} [{bm['ci_low']:+.3f}, {bm['ci_high']:+.3f}] | "
            f"{g['max_reg_qs_ratio_2021']:.4f} ({'PASS' if g['G2_2021_calm_safety'] else 'FAIL'}) | "
            f"{g['max_cov_worsen_2021']*100:+.2f}% / {g['max_cov_worsen_2022H2']*100:+.2f}% ({'PASS' if g['G3_coverage_calibration'] else 'FAIL'}) | "
            f"**{'ALL PASS' if g['ALL_PASS'] else 'FAIL'}** |"
        )

    lines += [
        "\n## 3. Stage 3 跨底座迁移结果（`fair-baselines-v1` `2022H2`，零重调参，3 种子均值）",
        "| 底座模型 | 校准方法 | 宏 QS ± SD | 宏 MAE ± SD | 80% / 90% 覆盖率 | NSW1 QS | QLD1 QS | TAS1 QS |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for bb in ("lightgbm", "dlinear", "patchtst"):
        for arm in ("base", "R28", "LS-CQR", "LS-ACI"):
            m = stage3[bb][arm]["macro"]
            sd = stage3[bb][arm]["macro_sd"]
            rq = stage3[bb][arm]["by_region_qs"]
            lines.append(
                f"| `{bb}` | `{arm}` | {m['qs_mean']:.2f} ± {sd['qs_std']:.2f} | {m['mae_mean']:.2f} ± {sd['mae_std']:.2f} | "
                f"{m['cov80_mean']*100:.1f}% / {m['cov90_mean']*100:.1f}% | {rq['NSW1']:.2f} | {rq['QLD1']:.2f} | {rq['TAS1']:.2f} |"
            )

    DOC_PATH.write_text("\n".join(lines) + "\n")
    print(f"[DONE] Saved {OUT_DIR / 'results.json'} and {DOC_PATH} in {results['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render-only", action="store_true", help="Render markdown report from saved results.json without recomputing.")
    args = parser.parse_args()
    if args.render_only:
        saved = json.loads((OUT_DIR / "results.json").read_text())
        _write_markdown_report(saved)
    else:
        main()
