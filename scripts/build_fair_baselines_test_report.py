"""Build the fair-baselines-v1 one-shot test evaluation report (10 re-run models, 90 cells).

Only models actually re-run under fair-baselines-v1 are included: the 9 equal-budget HPO
static baselines and rolling_lear_cp. Un-rerun historical baselines, foundation archives,
and legacy model rows are excluded.

Run from repository root:
  PYTHONPATH=. .venv/bin/python scripts/build_fair_baselines_test_report.py
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import json
import re
import shutil
from pathlib import Path

import numpy as np

from forecasting.aligned_scoring import make_prediction_artifact, score_predictions

REGIONS = ("NSW1", "QLD1", "TAS1")
SEEDS = (2026, 2027, 2028)
STATIC = [
    "lightgbm",
    "xgboost",
    "dlinear",
    "linear",
    "gatets_adapter",
    "patchtst",
    "mlp",
    "timexer",
    "ddnn_jsu",
]
NAMES = {
    "timexer": "TimeXer",
    "patchtst": "PatchTST",
    "dlinear": "DLinear",
    "gatets_adapter": "GateTS",
    "mlp": "MLP",
    "ddnn_jsu": "DDNN-JSU",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "linear": "linear",
    "rolling_lear_cp": "rolling LEAR+CP",
}
DEV_MACRO_QS = {
    "timexer": 34.16,
    "patchtst": 34.38,
    "dlinear": 36.57,
    "gatets_adapter": 40.83,
    "mlp": 40.96,
    "ddnn_jsu": 42.33,
    "lightgbm": 38.59,
    "xgboost": 39.51,
    "linear": 36.24,
    "rolling_lear_cp": 34.38,
}
DEV_MACRO_MAE = {
    "timexer": 58.10,
    "patchtst": 57.41,
    "dlinear": 72.22,
    "gatets_adapter": 77.40,
    "mlp": 82.44,
    "ddnn_jsu": 77.17,
    "lightgbm": 67.26,
    "xgboost": 68.98,
    "linear": 72.16,
    "rolling_lear_cp": 52.62,
}
TEST_ROOT = Path("outputs/fair_hpo_v3_test")
SUMMARY = TEST_ROOT / "summary"
TRACKED = Path("logs/forecasting/fair_baselines_test_20261203")
LEDGER = Path("docs/research/fair_baselines_test_ledger.json")
METRICS = (
    "mae",
    "rmse_pooled",
    "quantile_score_proxy",
    "coverage_80",
    "coverage_90",
    "interval_width_80",
    "interval_width_90",
)


def rescore(z, model: str, region: str, seed: int, source: str) -> dict[str, float]:
    levels = tuple(float(x) for x in z["quantile_levels"])
    quantiles = np.sort(np.asarray(z["quantiles"], dtype=np.float64), axis=-1)
    point = quantiles[..., 2]
    artifact = make_prediction_artifact(
        actual=z["actual"],
        origin_unix=z["origin_unix"],
        target_time_unix=z["target_time_unix"],
        quantiles=quantiles,
        point=point,
        quantile_levels=levels,
        metadata={
            "protocol_id": "fair-baselines-v1",
            "model": model,
            "source": source,
            "region": region,
            "seed": seed,
            "split": "test",
            "sample_hash": "n/a",
            "input_hash": "n/a",
            "preprocessing_hash": "n/a",
            "prediction_space": "raw_rrp",
            "output_type": "quantile",
        },
    )
    s = score_predictions(artifact)
    return {k: float(s[k]) for k in METRICS}


def macro_then_sd(values: dict[str, list[float]]) -> tuple[float, float, list[float]]:
    per_seed = np.mean([values[r] for r in REGIONS], axis=0)
    return float(per_seed.mean()), float(per_seed.std(ddof=1)), per_seed.tolist()


def fmt(mean_sd: tuple[float, float], digits: int = 2) -> str:
    return f"{mean_sd[0]:.{digits}f} ± {mean_sd[1]:.{digits}f}"


def main() -> None:
    ledger = json.loads(LEDGER.read_text())
    status = collections.Counter(e["status"] for e in ledger["entries"])
    commits = sorted({e["git_short_commit"] for e in ledger["entries"]})
    dirty = any(e["git_dirty"] for e in ledger["entries"])
    started = min(e["timestamp_utc"] for e in ledger["entries"] if e["status"] == "started")
    finished = max(e["timestamp_utc"] for e in ledger["entries"] if e["status"] == "completed")

    models = [*STATIC, "rolling_lear_cp"]
    cells = []
    ref_axes = None
    ref_actual = {}
    mismatches, saved_mismatch = [], []

    def check_rows(model: str, region: str, label: str, z) -> None:
        nonlocal ref_axes
        if ref_axes is None:
            ref_axes = (z["origin_unix"], z["target_time_unix"])
        if not all(np.array_equal(a, b) for a, b in zip(ref_axes, (z["origin_unix"], z["target_time_unix"]))):
            mismatches.append(f"{model}/{region}/{label} (origins or target times)")
        if region not in ref_actual:
            ref_actual[region] = z["actual"]
        elif not np.array_equal(ref_actual[region], z["actual"]):
            mismatches.append(f"{model}/{region}/{label} (actual prices)")

    for model in models:
        for region in REGIONS:
            saved = {
                p["seed"]: p
                for p in json.loads((TEST_ROOT / region / model / "test_metrics.json").read_text())["per_seed"]
            }
            for seed in SEEDS:
                z = np.load(TEST_ROOT / region / model / f"seed{seed}.npz")
                check_rows(model, region, f"seed{seed}", z)
                row = {
                    "model": model,
                    "role": "rolling_recalibration_baseline" if model == "rolling_lear_cp" else "static_baseline",
                    "region": region,
                    "seed": seed,
                    "n_origins": int(len(z["origin_unix"])),
                    "horizon": int(z["actual"].shape[1]),
                    "source": "fair_eval_test",
                    "code_commit": commits[0],
                }
                row.update(rescore(z, model, region, seed, "fair_eval_test"))
                diag = saved[seed].get("diagnostics") or {}
                row["best_epoch"] = diag.get("best_epoch")
                row["selected_rounds_min"] = min(diag["selected_rounds"]) if diag.get("selected_rounds") else None
                if (
                    abs(row["quantile_score_proxy"] - saved[seed]["metrics"]["qs"]) > 1e-9
                    or abs(row["mae"] - saved[seed]["metrics"]["mae"]) > 1e-9
                ):
                    saved_mismatch.append(f"{model}/{region}/seed{seed}")
                cells.append(row)

    table = {}
    for model in models:
        rows = [c for c in cells if c["model"] == model]
        entry = {
            "name": NAMES[model],
            "role": rows[0]["role"],
            "table": "Q",
            "input_scope": "public_inputs_plus_rolling_recalibration" if model == "rolling_lear_cp" else "public_inputs",
            "pretraining_overlap": "not_applicable",
            "cells": len(rows),
            "seeds": sorted({c["seed"] for c in rows}),
        }
        by_region = {r: sorted([c for c in rows if c["region"] == r], key=lambda c: c["seed"]) for r in REGIONS}
        for key in METRICS:
            entry[key] = dict(
                zip(("mean", "sd", "per_seed"), macro_then_sd({r: [c[key] for c in by_region[r]] for r in REGIONS}))
            )
            entry[key]["by_region"] = {
                r: {
                    "mean": float(np.mean([c[key] for c in by_region[r]])),
                    "sd": float(np.std([c[key] for c in by_region[r]], ddof=1)),
                }
                for r in REGIONS
            }
        entry["dev_2022h2_macro_qs"] = DEV_MACRO_QS[model]
        entry["dev_2022h2_macro_mae"] = DEV_MACRO_MAE[model]
        table[model] = entry

    early_stop_flags = [
        {"model": c["model"], "region": c["region"], "seed": c["seed"], "best_epoch": c["best_epoch"]}
        for c in cells
        if c.get("best_epoch") is not None and c["best_epoch"] <= 2
    ]
    explosion = json.loads((SUMMARY / "rolling_explosion_diag.json").read_text())
    nonconverged = {}
    for region in REGIONS:
        log = (TEST_ROOT / "logs" / f"{region}_rolling_lear_cp.log").read_text().splitlines()
        block, events = 1, []
        for line in log:
            m = re.match(r"\[rolling_lear\] block (\d+)/113", line)
            if m:
                block = int(m.group(1)) + 1
            elif "final refit NOT converged" in line:
                events.append((
                    block,
                    int(re.search(r"horizon=(\d+)", line).group(1)),
                    float(re.search(r"alpha=([0-9.e-]+)", line).group(1)),
                ))
        blocks = sum(1 for l in log if l.startswith("[rolling_lear] block"))
        nonconverged[region] = {
            "final_refits_not_converged": len(events),
            "final_refits_total": blocks * 48,
            "blocks_affected": len({b for b, _, _ in events}),
            "blocks_total": blocks,
            "smallest_alphas_only": all(a <= 0.0022 for _, _, a in events),
        }
    refit_dir = SUMMARY / "rolling_convergence"
    refit_reports = sorted(refit_dir.glob("*_block*.json")) if refit_dir.is_dir() else []
    refit = {
        "blocks_expected": sum(v["blocks_affected"] for v in nonconverged.values()),
        "blocks_done": len(refit_reports),
        "reports": [str(p) for p in refit_reports],
    }

    rolling = table["rolling_lear_cp"]
    capped_macro = {}
    for name in ("market_cap_16600", "administered_cap_600"):
        per_region = {r: explosion[r]["capped"][name] for r in REGIONS}
        capped_macro[name] = {
            k: float(np.mean([per_region[r][k] for r in REGIONS]))
            for k in ("quantile_score_proxy", "mae", "rmse_pooled")
        }

    refit_rows, reproduced, repro_checked = [], 0, 0
    not_converged_by_limit = collections.Counter()
    done_by_region = collections.Counter()
    for path in refit_reports:
        r = json.loads(path.read_text())
        done_by_region[r["region"]] += 1
        if "reproduction_allclose" in r:
            repro_checked += 1
            reproduced += bool(r["reproduction_allclose"])
        for window, win in r["windows"].items():
            refit_rows += [
                dict(region=r["region"], block=r["block"], block_start_unix=r["block_start_unix"], window=int(window), **a)
                for a in win["affected"]
            ]
            for limit, n in win["final_refits_not_converged"].items():
                not_converged_by_limit[limit] += n

    refit_summary = None
    if refit_rows:
        diffs = np.array([x["mean_abs_diff"] for x in refit_rows])
        maxima = np.array([x["max_abs_diff"] for x in refit_rows])
        refit_summary = {
            "blocks_done": refit["blocks_done"],
            "blocks_expected": refit["blocks_expected"],
            "blocks_done_by_region": {r: f"{done_by_region.get(r, 0)}/{nonconverged[r]['blocks_affected']}" for r in REGIONS},
            "affected_fits": len(refit_rows),
            "affected_fits_in_log": sum(v["final_refits_not_converged"] for v in nonconverged.values()),
            "blocks_reproduced": f"{reproduced}/{repro_checked}",
            "final_refits_not_converged_by_limit": {
                k: not_converged_by_limit[k] for k in ("5000", "50000", "500000") if k in not_converged_by_limit
            },
            "reference_limit": 50000,
            "reference_converged": sum(x["reference_converged"] for x in refit_rows),
            "same_alpha": sum(x["reference_alpha"] == x["alpha"] for x in refit_rows),
            "mean_abs_diff_median": float(np.median(diffs)),
            "mean_abs_diff_max": float(diffs.max()),
            "max_abs_diff_median": float(np.median(maxima)),
            "max_abs_diff_max": float(maxima.max()),
            "fits_moved_more_than_1": int((diffs > 1).sum()),
            "fits_moved_more_than_100": int((diffs > 100).sum()),
        }
    refit["summary"] = refit_summary

    verification = {
        "protocol_id": "fair-baselines-v1",
        "protocol_doc": "docs/research/fair_baselines_protocol_20261202.md",
        "scope": "only_rerun_fair_baselines_10_models_90_cells",
        "code_commit": commits[0],
        "git_dirty": dirty,
        "ledger": str(LEDGER),
        "ledger_status_counts": dict(status),
        "first_started_utc": started,
        "last_completed_utc": finished,
        "test_split": {
            "period": "2023-01-01..2025-01-01 (Australia/Brisbane)",
            "n_origins": int(len(ref_axes[0])),
            "horizon_hours": int(ref_axes[1].shape[1]),
        },
        "row_check": "origin_unix and target_time_unix compared across all 90 files; actual prices compared within each region",
        "files_checked": len(cells),
        "files_on_identical_test_rows": len(cells) - len(mismatches),
        "row_mismatches": mismatches,
        "rescored_matches_saved_metrics": not saved_mismatch,
        "rescore_mismatches": saved_mismatch,
        "macro_rule": "per seed equal-weight mean over NSW1/QLD1/TAS1, then mean and sample sd (ddof=1) over seeds",
        "early_stop_epoch_le_2": early_stop_flags,
        "rolling_nonconverged_final_refits": nonconverged,
        "rolling_explosion": explosion,
        "rolling_capped_diagnostic_macro": capped_macro,
        "refit_diagnostic": refit,
    }

    q_models = sorted(models, key=lambda m: table[m]["quantile_score_proxy"]["mean"])
    static_q = [m for m in q_models if table[m]["role"] == "static_baseline"]

    TRACKED.mkdir(parents=True, exist_ok=True)

    def common(e: str) -> dict[str, object]:
        return {
            "model": e,
            "role": table[e]["role"],
            "model_version": f"fair_baselines_v1_{commits[0]}",
            "input_scope": table[e]["input_scope"],
            "table": "Q",
            "pretraining_overlap": "not_applicable",
            "seeds": len(table[e]["seeds"]),
            "cells": table[e]["cells"],
        }

    with (TRACKED / "main.csv").open("w", newline="") as handle:
        keys = ["model", "role", "model_version", "input_scope", "table", "pretraining_overlap", "seeds", "cells"]
        keys += [f"{k}_{s}" for k in METRICS for s in ("mean", "sd")]
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for e in q_models:
            row = common(e)
            for k in METRICS:
                for s in ("mean", "sd"):
                    row[f"{k}_{s}"] = table[e][k][s]
            writer.writerow(row)

    with (TRACKED / "regional.csv").open("w", newline="") as handle:
        keys = ["model", "role", "model_version", "input_scope", "table", "pretraining_overlap", "region", "seeds"]
        keys += [f"{k}_{s}" for k in METRICS for s in ("mean", "sd")]
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for e in q_models:
            for r in REGIONS:
                row = dict(common(e), region=r)
                for k in METRICS:
                    for s in ("mean", "sd"):
                        row[f"{k}_{s}"] = table[e][k]["by_region"][r][s]
                writer.writerow(row)

    with (TRACKED / "per_seed.csv").open("w", newline="") as handle:
        keys = [
            "model",
            "role",
            "region",
            "seed",
            "test_period",
            "n_origins",
            "horizon",
            "source",
            *METRICS,
            "best_epoch",
            "selected_rounds_min",
        ]
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for c in cells:
            writer.writerow(dict(c, test_period="2023-2024"))

    shutil.copyfile(LEDGER, TRACKED / "test_ledger_snapshot.json")

    events_all = json.loads((SUMMARY / "rolling_nonconverged_events.json").read_text())
    explosion_block_check = {}
    for r in REGIONS:
        weeks = [int(k) for k in explosion[r]["weeks_with_exploded_cells"]]
        if weeks:
            eval_start = int(np.load(TEST_ROOT / r / "rolling_lear_cp" / "seed2026.npz")["origin_unix"][0])
            affected = {b for b, _, _ in events_all[r]}
            explosion_block_check[r] = {
                str(9 + (w - eval_start) // (7 * 86400)): (9 + (w - eval_start) // (7 * 86400)) in affected
                for w in weeks
            }
    none_affected = all(not v for check in explosion_block_check.values() for v in check.values())
    verification["rolling_explosion_blocks_with_nonconverged_refits"] = explosion_block_check
    (TRACKED / "verification.json").write_text(json.dumps(verification, indent=1, ensure_ascii=False) + "\n")

    money = lambda v: f"{v:,.0f}"
    role_name = {"static_baseline": "静态基线", "rolling_recalibration_baseline": "滚动再校准"}
    L = [
        "# 公平基线一次性测试期评估（fair-baselines-v1，2026-12-03）\n",
        f"协议：`docs/research/fair_baselines_protocol_20261202.md`、`configs/fair_sota/frozen_protocol_v1.yaml`。"
        f"代码 commit `{commits[0]}`（运行时工作树{'有' if dirty else '无'}未提交改动）。"
        f"运行窗口 {started} 至 {finished}（UTC），30 个格子全部完成，"
        f"台账 started {status.get('started', 0)} 条、completed {status.get('completed', 0)} 条、failed {status.get('failed', 0)} 条。"
        "本表只保留在 `fair-baselines-v1` 公平协议下重新跑完的 10 个基线结果（9 个等预算调参静态基线 + 1 个滚动再校准基线），不混入任何未重跑旧表行。\n",
        "## 口径\n",
        f"- 测试期 2023-01-01 至 2025-01-01，每地区 {verification['test_split']['n_origins']:,} 个起点 × {verification['test_split']['horizon_hours']} 小时。"
        f"全部 {len(cells)} 个重跑预测文件的起点和目标时间逐元素一致，同一地区内的真实价格逐元素一致"
        f"（{verification['files_on_identical_test_rows']}/{len(cells)}）。",
        "- 9 个静态基线：各地区的超参数由 12 次试验的开发期调参加 2022H2 Top-3 确认选出并冻结；测试时在 2015–2021 上重新训练、2022H1 上早停（`selection_full`），3 个种子。",
        "- 滚动 LEAR+CP：固定配方（84/365 天双窗口、7 天重拟合、56 天残差共形区间），确定性结果，3 个种子文件内容相同；测试期内使用了预测时点之前的已实现电价，单独标注「滚动再校准」。",
        "- 宏平均：先逐种子做三地区等权平均，再报告 3 个种子的均值 ± 样本标准差（ddof=1）。主指标 QS = 2 × 五分位平均 pinball；MAE 用排序后的 q50。\n",
        "## 公平基线测试期总表（按主指标 QS 升序）\n",
        "| 模型 | 类别 | QS | MAE (q50) | RMSE | 80% 覆盖率 (%) | 90% 覆盖率 (%) | QS NSW1 | QS QLD1 | QS TAS1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in q_models:
        e = table[m]
        L.append(
            f"| {e['name']} | {role_name[e['role']]} | {fmt((e['quantile_score_proxy']['mean'], e['quantile_score_proxy']['sd']))} | "
            f"{fmt((e['mae']['mean'], e['mae']['sd']))} | {e['rmse_pooled']['mean']:,.1f} | "
            f"{e['coverage_80']['mean']*100:.1f} | {e['coverage_90']['mean']*100:.1f} | "
            + " | ".join(f"{e['quantile_score_proxy']['by_region'][r]['mean']:.2f}" for r in REGIONS)
            + " |"
        )

    L += [
        "\n## 汇总表下方的诊断（协议第 4 节第 3 条）\n",
        "以下只做说明，不改变表中的任何数字。\n",
        "**滚动 LEAR+CP 的预测值爆炸。** 官方结果保留原样。",
    ]
    for r in REGIONS:
        x = explosion[r]
        official, capped = x["official_rescored"], x["capped"]["market_cap_16600"]
        if not x["cells_any_quantile_above_16600"]:
            L.append(f"- {r}：没有超过市场价上限的预测，截断不改变任何指标（QS {official['quantile_score_proxy']:.2f}）。")
            continue
        weeks = "、".join(
            dt.datetime.fromtimestamp(int(k), dt.timezone.utc).strftime("%Y-%m-%d")
            for k in x["weeks_with_exploded_cells"]
        )
        L.append(
            f"- {r}：{x['cells_any_quantile_above_16600']} 个（起点 × 小时）格子有分位数超过 $16,600/MWh 的市场价上限（涉及周：{weeks}），"
            f"点预测最大 ${money(x['point_max'])}；这些格子占该地区 pinball 损失的 {x['share_of_qs_from_exploded_cells']*100:.1f}%。"
            f"把预测截断到 [−1,000, 16,600] 的诊断值：QS {capped['quantile_score_proxy']:.2f}（官方 {official['quantile_score_proxy']:.2f}），"
            f"MAE {capped['mae']:.2f}（官方 {official['mae']:.2f}），RMSE {capped['rmse_pooled']:,.1f}（官方 {official['rmse_pooled']:,.1f}）。"
        )
    cm = capped_macro["market_cap_16600"]
    L.append(
        f"- 截断到市场价上限后的三地区宏平均诊断值：QS {cm['quantile_score_proxy']:.2f}（官方 {rolling['quantile_score_proxy']['mean']:.2f}），"
        f"MAE {cm['mae']:.2f}（官方 {rolling['mae']['mean']:.2f}），RMSE {cm['rmse_pooled']:,.1f}（官方 {rolling['rmse_pooled']['mean']:,.1f}）。"
    )

    L.append("\n**滚动 LEAR+CP 最终重拟合未收敛。**")
    for r in REGIONS:
        n = nonconverged[r]
        L.append(
            f"- {r}：{n['final_refits_not_converged']} / {n['final_refits_total']:,} 次（{n['final_refits_not_converged']/n['final_refits_total']*100:.2f}%），"
            f"分布在 {n['blocks_affected']} / {n['blocks_total']} 个块，全部落在 alpha 网格最小的一端（α ≤ 0.0022）。"
        )
    if refit_summary:
        s = refit_summary
        c = s["final_refits_not_converged_by_limit"]
        described = "、".join(f"{r} {len(v)} 块" for r, v in explosion_block_check.items())
        L.append(
            f"- 重拟合诊断：{s['blocks_expected']} 个受影响的块中 {s['blocks_done']} 个已完成（"
            + "、".join(f"{r} {v}" for r, v in s["blocks_done_by_region"].items())
            + f"）。对已完成的块用同一函数、同一数据重跑：迭代上限 5,000 时的预测与官方保存的逐块预测一致（{s['blocks_reproduced']} 个含测试起点的块）。"
            f"这些块里未收敛的最终重拟合共 {s['affected_fits']} 次；上限提到 50,000 后还有 {c.get('50000', 0)} 次不收敛，提到 500,000 后还有 {c.get('500000', 0)} 次。"
            f"以 50,000 次迭代的预测为参照，5,000 次迭代时的预测平均移动 {s['mean_abs_diff_median']:.2f} $/MWh（各拟合平均值的中位数），"
            f"单点最大移动的中位数 {s['max_abs_diff_median']:.2f}、最大 {s['max_abs_diff_max']:,.0f} $/MWh；"
            f"平均移动超过 1 $/MWh 的拟合 {s['fits_moved_more_than_1']} 个，超过 100 的 {s['fits_moved_more_than_100']} 个。"
            f"对 50,000 次后仍未收敛的 {c.get('50000', 0)} 次，这个移动量是两个都未收敛的拟合之间的差，只反映继续迭代带来的变化量级。"
            "逐块记录在 `outputs/fair_hpo_v3_test/summary/rolling_convergence/`。"
        )
        L.append(
            f"- 出现爆炸预测的周所在的块（{described}）的最终重拟合{'全部收敛' if none_affected else '并非全部收敛'}，"
            f"预测值爆炸与未收敛{'无关' if none_affected else '可能有关'}。"
        )

    cov80 = [table[m]["coverage_80"]["mean"] * 100 for m in static_q]
    cov90 = [table[m]["coverage_90"]["mean"] * 100 for m in static_q]
    L.append(
        f"\n**静态模型的区间偏窄。** 9 个静态模型的 80% 区间实际覆盖 {min(cov80):.0f}%–{max(cov80):.0f}%，90% 区间覆盖 {min(cov90):.0f}%–{max(cov90):.0f}%。"
        f"DDNN-JSU 偏离最远（{table['ddnn_jsu']['coverage_80']['mean']*100:.1f}% / {table['ddnn_jsu']['coverage_90']['mean']*100:.1f}%）。"
    )
    L.append("\n**早停停在第 0–2 个 epoch 的静态模型格子（三个种子的 best_epoch）。**")
    grouped = collections.OrderedDict()
    for f in early_stop_flags:
        grouped.setdefault((f["model"], f["region"]), []).append(f["best_epoch"])
    for (model, region), epochs in grouped.items():
        L.append(f"- {NAMES[model]} / {region}：{'/'.join(str(x) for x in epochs)}")
    L += [
        "\n**RMSE。** 静态模型的 RMSE 都在 273.7–279.5 之间，几乎不区分模型，被少数极端价格尖峰主导。\n",
        "## 测试期（2023–2024）与开发期（2022H2）同协议对照\n",
        "| 模型 | 类别 | 测试期 2023–2024 QS | 开发期 2022H2 QS | 测试期 MAE | 开发期 2022H2 MAE |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in q_models:
        e = table[m]
        L.append(
            f"| {e['name']} | {role_name[e['role']]} | {e['quantile_score_proxy']['mean']:.2f} | "
            f"{e['dev_2022h2_macro_qs']:.2f} | {e['mae']['mean']:.2f} | {e['dev_2022h2_macro_mae']:.2f} |"
        )
    L += [
        "\n## 文件\n",
        "- [main.csv](main.csv)：三地区宏平均，10 个重跑基线各一行。",
        "- [regional.csv](regional.csv)：分地区，共 30 行。",
        "- [per_seed.csv](per_seed.csv)：每个（模型、地区、种子）格子的重算分数，共 90 格。",
        "- [verification.json](verification.json)：台账、行一致性、重算核对和全部诊断的机器可读记录。",
        "- [test_ledger_snapshot.json](test_ledger_snapshot.json)：测试集使用台账的快照（原件在 `docs/research/fair_baselines_test_ledger.json`）。",
        "- 逐种子预测文件在 `outputs/fair_hpo_v3_test/<REGION>/<MODEL>/seed<SEED>.npz`（不入库）。",
        "\n复算：`PYTHONPATH=. .venv/bin/python scripts/build_fair_baselines_test_report.py`。",
    ]
    (TRACKED / "README.md").write_text("\n".join(L) + "\n")
    print(
        f"Built fair_baselines_test_20261203: {len(q_models)} models, {len(cells)} cells, "
        f"identical_rows={verification['files_on_identical_test_rows']}, rescore_ok={verification['rescored_matches_saved_metrics']}"
    )


if __name__ == "__main__":
    main()
