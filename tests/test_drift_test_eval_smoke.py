"""Unit & smoke verification for the one-shot 2023-2024 formal test evaluator (synthetic data only)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forecasting.aligned_inputs import INPUT_KEYS, AlignedSplit
from forecasting.drift_adaptation import TimelineMemmapCache, paired_block_bootstrap_ci
from scripts.run_drift_adaptation_test_eval import (
    EXPECTED_FROZEN_SHA256,
    PROTOCOL_ID,
    REGIONS,
    SEEDS,
    YEAR_2024_START_AEST_UNIX,
    _calibrate_with_2022h2_warmup,
    aggregate_method_cells,
    append_drift_test_ledger,
    render_test_markdown_report,
    score_prediction_cell,
    verify_and_load_frozen_selections,
)


def test_frozen_selection_sha256_lock_and_tamper_rejection(tmp_path: Path) -> None:
    loaded = verify_and_load_frozen_selections()
    assert loaded["verified_sha256"] == EXPECTED_FROZEN_SHA256
    assert loaded["route1"]["R1_Winner"]["name"] == "roll42_balanced"
    assert loaded["route3"]["full"]["R3_Winner"]["name"] == "anchor70_t6"

    bad_r1 = tmp_path / "tampered_r1.json"
    bad_r1.write_text('{"tampered": true}\n')
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        verify_and_load_frozen_selections(
            frozen_paths={
                "route1": bad_r1,
                "route2": Path("docs/research/route2_selection_frozen_20261204.json"),
                "route3": Path("docs/research/route3_selection_frozen_20261205.json"),
            }
        )


def test_timeline_memmap_allow_test_flag(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n, h = 40, 24
    inputs = {
        "history_values": rng.normal(size=(n, 72, 1)).astype(np.float32),
        "history_calendar": np.zeros((n, 72, 4), dtype=np.float32),
        "future_calendar": np.zeros((n, h, 4), dtype=np.float32),
        "future_exogenous": np.zeros((n, h, 2), dtype=np.float32),
        "history_exogenous": np.zeros((n, 72, 2), dtype=np.float32),
    }
    inputs = {k: inputs[k] for k in INPUT_KEYS if k in inputs}
    for k in INPUT_KEYS:
        if k not in inputs:
            inputs[k] = np.zeros((n, h, 1), dtype=np.float32)
    orig = 1_672_495_200 + np.arange(n, dtype=np.int64) * 3600
    tt = orig[:, None] + np.arange(1, h + 1, dtype=np.int64)[None, :] * 3600
    actual = rng.normal(loc=80.0, scale=20.0, size=(n, h)).astype(np.float64)
    meta = {
        "region": "NSW1",
        "split": "test",
        "price_transform": "identity",
        "target_mean": 0.0,
        "target_std": 1.0,
        "preprocessing_hash": "syn_hash",
    }
    sp_test = AlignedSplit(inputs, actual, orig, tt, meta, actual.astype(np.float32), None)

    with pytest.raises(RuntimeError, match="Refusing to cache held-out test split"):
        TimelineMemmapCache.from_splits(
            [sp_test],
            tmp_path / "blocked_cache",
            region="NSW1",
            timeline_id="syn",
            fold_bounds={"f": (int(orig[0]), int(orig[-1]) + 1)},
            warmup_bounds={"f": (int(orig[0]), int(orig[-1]) + 1)},
            allow_test=False,
        )

    ok_cache = TimelineMemmapCache.from_splits(
        [sp_test],
        tmp_path / "allowed_eval_cache",
        region="NSW1",
        timeline_id="syn",
        fold_bounds={"f": (int(orig[0]), int(orig[-1]) + 1)},
        warmup_bounds={"f": (int(orig[0]), int(orig[-1]) + 1)},
        allow_test=True,
    )
    assert ok_cache.n_origins == n


def test_scoring_aggregation_ledger_and_report_rendering_smoke(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    n_warm, n_eval, h = 80, 120, 24
    # Span across YEAR_2024_START_AEST_UNIX so both 2023 and 2024 buckets are non-empty
    eval_o = YEAR_2024_START_AEST_UNIX - 60 * 3600 + np.arange(n_eval, dtype=np.int64) * 3600
    warm_o = eval_o[0] - 86400 - np.arange(n_warm, dtype=np.int64)[::-1] * 3600
    eval_tt = eval_o[:, None] + np.arange(1, h + 1, dtype=np.int64)[None, :] * 3600

    warm_a = rng.normal(loc=90.0, scale=40.0, size=(n_warm, h))
    eval_a = rng.normal(loc=95.0, scale=45.0, size=(n_eval, h))
    eval_a[0, 0] = 450.0   # spike >= 300
    eval_a[1, 0] = -35.0   # negative < 0

    aci_params = {"w_loc": 7, "beta_loc": 1.0, "c_loc": 40.0, "eta": 0.03, "rho": 0.001}
    ablation_ids = [
        ("FairHPO-Static-LGBM", "Tier1_Static_Baseline"),
        ("FairHPO-Static-DLinear", "Tier1_Static_Baseline"),
        ("FairHPO-Static-PatchTST", "Tier1_Static_Baseline"),
        ("FairHPO-Static-TimeXer", "Tier1_Static_Baseline"),
        ("Rolling-LEAR+CP", "Tier3_Rolling_Baseline"),
        ("DualTimesField_GlobalZ", "Tier1_Static_Ours"),
        ("DualTimesField_GlobalZ+LS-ACI", "Tier2_Online_Calibrated_Ours"),
        ("DualTimesField_R3", "Tier1_Static_Ours"),
        ("FairHPO-Static-LGBM+LS-ACI", "Tier2_Online_Calibrated_Baseline"),
        ("DualTimesField_R3+LS-ACI", "Tier2_Online_Calibrated_Ours"),
        ("Route1_RollLGBM", "Tier3_Rolling_Ours"),
        ("Route1_RollLGBM+LS-ACI", "Tier3_Rolling_Ours"),
        ("Unified_Full_NoACI", "Tier3_Rolling_Ours"),
        ("Unified_Full+LS-ACI", "Tier3_Rolling_Ours"),
    ]

    methods_summary = {}
    all_cells = {}
    for idx, (mid, tier) in enumerate(ablation_ids):
        cells = {}
        for r in REGIONS:
            for s in SEEDS:
                noise = (10.0 - 0.4 * idx) + rng.normal(0.0, 1.0, size=(n_eval, h))
                med = eval_a + noise
                q_raw = np.stack([med - 50, med - 35, med, med + 35, med + 50], axis=-1)
                if "+LS-ACI" in mid:
                    w_med = warm_a + rng.normal(5.0, 2.0, size=(n_warm, h))
                    wq = np.stack([w_med - 40, w_med - 25, w_med, w_med + 25, w_med + 40], axis=-1)
                    q_use = _calibrate_with_2022h2_warmup(wq, warm_a, warm_o, q_raw, eval_a, eval_o, aci_params)
                else:
                    q_use = q_raw
                cells[(r, s)] = score_prediction_cell(
                    q_use, eval_a, eval_o, eval_tt, model=mid, region=r, seed=s
                )
        all_cells[mid] = cells
        methods_summary[mid] = aggregate_method_cells(mid, tier, f"role-{mid}", cells)

    c_q = {r: np.mean([all_cells["Unified_Full+LS-ACI"][(r, s)]["per_origin_qs"] for s in SEEDS], axis=0) for r in REGIONS}
    r_q = {r: np.mean([all_cells["FairHPO-Static-LGBM"][(r, s)]["per_origin_qs"] for s in SEEDS], axis=0) for r in REGIONS}
    boot = {
        "Tier3: Unified_Full+LS-ACI vs FairHPO-Static-LGBM": {
            "cand": "Unified_Full+LS-ACI",
            "ref": "FairHPO-Static-LGBM",
            "qs_diff": paired_block_bootstrap_ci(c_q, r_q, {r: eval_o for r in REGIONS}, block_days=2, n_boot=100, seed=2026),
            "mae_diff": paired_block_bootstrap_ci(c_q, r_q, {r: eval_o for r in REGIONS}, block_days=2, n_boot=100, seed=2026),
        }
    }
    payload = {
        "protocol_id": PROTOCOL_ID,
        "executed_at_utc": "2026-12-05T10:30:00Z",
        "elapsed_seconds": 42.0,
        "regions": list(REGIONS),
        "seeds": list(SEEDS),
        "git_provenance": {"git_commit": "abc1234", "git_short_commit": "abc1234", "git_dirty": False},
        "frozen_sha256": EXPECTED_FROZEN_SHA256,
        "methods": methods_summary,
        "bootstrap_comparisons": boot,
    }
    md = render_test_markdown_report(payload)
    assert "## 1. 主对比总表" in md
    assert "## 2. 路线 1 / 2 / 3 分开与组合正交消融表" in md
    assert "Unified_Full+LS-ACI" in md

    ledger_path = tmp_path / "ledger.json"
    entries = append_drift_test_ledger(ledger_path, {"status": "started"})
    assert len(entries) == 1
    entries2 = append_drift_test_ledger(ledger_path, {"status": "completed"})
    assert len(entries2) == 2
