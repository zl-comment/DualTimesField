"""Verify the published fair-baselines-v1 tables strictly retain only the 10 re-run models."""
import csv
import json
from pathlib import Path

EXPECTED_MAIN_MODELS = [
    "baseline_lightgbm",
    "baseline_xgboost",
    "baseline_dlinear",
    "baseline_linear",
    "baseline_gatets_adapter",
    "baseline_patchtst",
    "baseline_mlp",
    "baseline_timexer",
    "rolling_lear_cp",
    "baseline_ddnn_jsu",
]
EXPECTED_REPORT_MODELS = [
    "lightgbm",
    "xgboost",
    "dlinear",
    "linear",
    "gatets_adapter",
    "patchtst",
    "mlp",
    "timexer",
    "rolling_lear_cp",
    "ddnn_jsu",
]


def test_published_fair_baseline_tables_contain_only_10_rerun_models():
    main_dir = Path("logs/forecasting/main_comparison_20261204")
    rep_dir = Path("logs/forecasting/fair_baselines_test_20261203")

    with (main_dir / "main.csv").open(newline="") as f:
        main_rows = list(csv.DictReader(f))
    assert [r["model"] for r in main_rows] == EXPECTED_MAIN_MODELS
    assert all(r["table"] == "Q" for r in main_rows)

    with (main_dir / "per_seed.csv").open(newline="") as f:
        per_seed = list(csv.DictReader(f))
    assert len(per_seed) == 90

    ver = json.loads((main_dir / "verification.json").read_text())
    assert ver["state"] == "complete"
    assert ver["outputs"] == 10
    assert ver["cells"] == 90
    assert ver["cells_rescored_exactly"] is True
    assert ver["test_ledger"]["status_counts"] == {"started": 30, "completed": 30}

    with (rep_dir / "main.csv").open(newline="") as f:
        rep_rows = list(csv.DictReader(f))
    assert [r["model"] for r in rep_rows] == EXPECTED_REPORT_MODELS

    with (rep_dir / "per_seed.csv").open(newline="") as f:
        rep_cells = list(csv.DictReader(f))
    assert len(rep_cells) == 90

    readme = (rep_dir / "README.md").read_text()
    for excluded in ("Chronos-2", "TabPFN-3", "Moirai-2", "TimesFM", "Full_joint"):
        assert excluded not in readme
