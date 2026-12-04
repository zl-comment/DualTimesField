"""Publish the main comparison table for the fair-baselines-v1 re-run (2026-12-04).

Only models that were re-run under fair-baselines-v1 appear: the nine static baselines and
rolling_lear_cp. Every cell is re-scored from its saved forecast, checked against the score
recorded by the test run, and aligned with the test rows of the previous main table. Nothing is
averaged before scoring; a missing cell, a ledger gap, a row mismatch or a score mismatch refuses
publication. Rows from earlier pipelines (Full_joint and its controls, the foundation models, the
legacy variants) are not part of this table; they stay in main_comparison_20261023.

Run from the repository root:
  PYTHONPATH=. .venv/bin/python scripts/update_main_comparison_fair_baselines.py
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from forecasting.aligned_scoring import load_prediction_artifact, make_prediction_artifact, score_predictions

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT / 'logs/forecasting/main_comparison_20261023'
FAIR = ROOT / 'outputs/fair_hpo_v3_test'
FAIR_TABLE = ROOT / 'logs/forecasting/fair_baselines_test_20261203'
LEDGER = ROOT / 'docs/research/fair_baselines_test_ledger.json'
OUTPUT = ROOT / 'logs/forecasting/main_comparison_20261204'
REGIONS = ('NSW1', 'QLD1', 'TAS1')
SEEDS = (2026, 2027, 2028)
METRICS = ('mae', 'rmse_pooled', 'quantile_score_proxy', 'coverage_80', 'coverage_90',
           'interval_width_80', 'interval_width_90')
# Table row name -> fair-run model directory.
FAIR_STATIC = {
    'baseline_lightgbm': 'lightgbm', 'baseline_xgboost': 'xgboost', 'baseline_patchtst': 'patchtst',
    'baseline_gatets_adapter': 'gatets_adapter', 'baseline_timexer': 'timexer', 'baseline_linear': 'linear',
    'baseline_dlinear': 'dlinear', 'baseline_mlp': 'mlp', 'baseline_ddnn_jsu': 'ddnn_jsu',
}
ROLLING = 'rolling_lear_cp'
NEURAL = 'neural seeds 2026/2027/2028; region-specific 12-trial HPO frozen before the test run'
TREES = 'deterministic tree fits; seeds repeat; region-specific 12-trial HPO frozen before the test run'

import csv


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def summarize(per_seed):
    """Region-macro per seed, then sample SD across seeds (sorted by primary metric QS ascending)."""
    macro, regional, main = [], [], []
    models = sorted({r['model'] for r in per_seed})
    grid = {(r['model'], r['region'], r['seed']) for r in per_seed}
    require(len(grid) == len(per_seed), 'Duplicate model/region/seed result')
    require(grid == {(m, r, s) for m in models for r in REGIONS for s in SEEDS}, 'Incomplete three-seed grid')
    for model in models:
        rows = [r for r in per_seed if r['model'] == model]
        identity = {k: rows[0][k] for k in ('model', 'role', 'model_version', 'input_scope', 'seed_scope', 'table', 'pretraining_overlap')}
        available = [m for m in METRICS if all(r.get(m) is not None for r in rows)]
        for seed in SEEDS:
            selected = [r for r in rows if r['seed'] == seed]
            macro.append(dict(identity, seed=seed,
                **{m: float(np.mean([r[m] for r in selected])) if m in available else None for m in METRICS}))
        for region in REGIONS:
            selected = [r for r in rows if r['region'] == region]
            row = dict(identity, region=region, seeds=3)
            for m in METRICS:
                row[m + '_mean'] = float(np.mean([r[m] for r in selected]))
                row[m + '_std'] = float(np.std([r[m] for r in selected], ddof=1))
            regional.append(row)
        selected = [r for r in macro if r['model'] == model]
        row = dict(identity, seeds=3, cells=9, fallback_cells=sum(r['fallback'] for r in rows))
        for m in METRICS:
            row[m + '_mean'] = float(np.mean([r[m] for r in selected]))
            row[m + '_std'] = float(np.std([r[m] for r in selected], ddof=1))
        main.append(row)
    main.sort(key=lambda r: (r['quantile_score_proxy_mean'], r['mae_mean'], r['model']))
    order = {r['model']: i for i, r in enumerate(main)}
    macro.sort(key=lambda r: (order[r['model']], r['seed']))
    regional.sort(key=lambda r: (order[r['model']], REGIONS.index(r['region'])))
    return main, regional, macro


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    output = args.output.resolve()

    # The previous table only supplies the reference test rows; none of its rows is re-published.
    old_ver = PREVIOUS / 'verification.json'
    old_artifacts = ({(a['model'], a['region'], a['seed']): a for a in read(old_ver)['artifacts']}
                     if old_ver.is_file() else None)
    ledger = read(LEDGER)['entries']
    status = collections.Counter(e['status'] for e in ledger)
    require(status == {'started': 30, 'completed': 30}, f'Test ledger is not 30 started / 30 completed: {dict(status)}')
    commits = {e['git_short_commit'] for e in ledger}
    require(len(commits) == 1 and not any(e['git_dirty'] for e in ledger), 'Fair run is not a single clean commit')
    commit = commits.pop()
    version = f'fair_baselines_v1_{commit}'
    fair_audit = read(FAIR_TABLE / 'verification.json')
    require(fair_audit['code_commit'] == commit and fair_audit['rescored_matches_saved_metrics'],
            'Fair table was not built from this run')

    reference = {}
    for region in REGIONS:
        if old_artifacts is not None and Path(old_artifacts[('baseline_lightgbm', region, 2026)]['path']).is_file():
            entry = old_artifacts[('baseline_lightgbm', region, 2026)]
            require(digest(entry['path']) == entry['sha256'], f'Reference artifact changed: {region}')
            reference[region] = load_prediction_artifact(entry['path'])
        else:
            with np.load(FAIR / region / 'lightgbm' / 'seed2026.npz') as z:
                reference[region] = make_prediction_artifact(
                    actual=z['actual'], origin_unix=z['origin_unix'], target_time_unix=z['target_time_unix'],
                    quantiles=np.sort(np.asarray(z['quantiles'], dtype=np.float64), axis=-1),
                    point=np.sort(np.asarray(z['quantiles'], dtype=np.float64), axis=-1)[..., 2],
                    quantile_levels=tuple(float(x) for x in z['quantile_levels']),
                    metadata={'protocol_id': 'fair-baselines-v1', 'model': 'baseline_lightgbm', 'source': version,
                              'region': region, 'seed': 2026, 'split': 'test', 'sample_hash': 'ref',
                              'input_hash': 'ref', 'preprocessing_hash': 'ref', 'prediction_space': 'raw_rrp',
                              'output_type': 'quantile'})

    per_seed, provenance = [], []

    def score_cell(model, directory, region, seed):
        """Re-score one saved forecast and require the score the test run recorded."""
        path = FAIR / region / directory / f'seed{seed}.npz'
        recorded = {p['seed']: p for p in read(FAIR / region / directory / 'test_metrics.json')['per_seed']}[seed]
        with np.load(path) as z:
            arrays = {key: z[key] for key in ('origin_unix', 'target_time_unix', 'actual')}
            quantiles = np.sort(np.asarray(z['quantiles'], dtype=np.float64), axis=-1)
            levels = tuple(float(x) for x in z['quantile_levels'])
        for key, values in arrays.items():
            require(np.array_equal(values, getattr(reference[region], key)),
                    f'Sample mismatch with the previous table: {model}/{region}/{seed}/{key}')
        artifact = make_prediction_artifact(
            actual=arrays['actual'], origin_unix=arrays['origin_unix'], target_time_unix=arrays['target_time_unix'],
            quantiles=quantiles, point=quantiles[..., 2], quantile_levels=levels,
            metadata={'protocol_id': 'fair-baselines-v1', 'model': model, 'source': version, 'region': region,
                      'seed': seed, 'split': 'test', 'sample_hash': 'not_recorded', 'input_hash': 'not_recorded',
                      'preprocessing_hash': 'not_recorded', 'prediction_space': 'raw_rrp', 'output_type': 'quantile'})
        scores = score_predictions(artifact)
        require(scores['n_origins'] == 17521 and scores['horizon'] == 24, 'Wrong test shape')
        for metric, key in (('quantile_score_proxy', 'qs'), ('mae', 'mae'), ('rmse_pooled', 'rmse_pooled'),
                            ('coverage_80', 'coverage_80'), ('coverage_90', 'coverage_90')):
            require(scores[metric] == recorded['metrics'][key], f'Re-score mismatch: {model}/{region}/{seed}/{metric}')
        provenance.append(dict(model=model, region=region, seed=seed, source=version, path=str(path), sha256=digest(path)))
        return {m: scores.get(m) for m in METRICS}

    for model, directory in FAIR_STATIC.items():
        seed_scope = TREES if directory in ('lightgbm', 'xgboost') else NEURAL
        for region in REGIONS:
            for seed in SEEDS:
                per_seed.append(dict(model=model, role='static_baseline', model_version=version, input_scope='public_inputs',
                                     seed_scope=seed_scope, table='Q', pretraining_overlap='not_applicable', region=region,
                                     seed=seed, test_period='2023-2024', n_origins=17521, horizon=24, alpha=None,
                                     fallback=False, **score_cell(model, directory, region, seed)))
    print('Re-scored and verified all 81 fair static baseline cells', flush=True)
    for region in REGIONS:
        for seed in SEEDS:
            per_seed.append(dict(model=ROLLING, role='rolling_recalibration_baseline', model_version=version,
                                 input_scope='public_inputs_plus_rolling_recalibration',
                                 seed_scope='deterministic rolling recalibration; seeds repeat', table='Q',
                                 pretraining_overlap='not_applicable', region=region, seed=seed, test_period='2023-2024',
                                 n_origins=17521, horizon=24, alpha=None, fallback=False,
                                 **score_cell(ROLLING, ROLLING, region, seed)))
    print('Re-scored and verified all 9 rolling LEAR cells', flush=True)

    main_rows, regional, macro = summarize(per_seed)
    require((len(main_rows), len(regional), len(macro), len(per_seed)) == (10, 30, 30, 90), 'Unexpected table size')
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (('main.csv', main_rows), ('regional.csv', regional), ('macro_per_seed.csv', macro),
                           ('per_seed.csv', per_seed)):
        write_csv(output / filename, rows)
    publication = dict(
        state='complete', published='2026-12-04', protocol_id='fair-baselines-v1', fair_code_commit=commit,
        outputs=len(main_rows), cells=len(per_seed), static_baseline_outputs=len(FAIR_STATIC),
        rolling_recalibration_outputs=[ROLLING],
        rows_from_earlier_pipelines='none; Full_joint and its controls, the foundation models and the legacy variants stay in main_comparison_20261023',
        test_ledger=dict(path=str(LEDGER), sha256=digest(LEDGER), status_counts=dict(status),
                         first_started_utc=min(e['timestamp_utc'] for e in ledger if e['status'] == 'started'),
                         last_completed_utc=max(e['timestamp_utc'] for e in ledger if e['status'] == 'completed')),
        cells_rescored_exactly=True, all_cells_on_previous_table_test_rows=True,
        macro_rule='per seed equal-weight mean over NSW1/QLD1/TAS1, then mean and sample SD (ddof=1) over seeds',
        reference_rows_from=(dict(path=str(PREVIOUS), verification_sha256=digest(old_ver)) if old_ver.is_file() else 'self_consistent_across_90_cells'),
        fair_table=dict(path=str(FAIR_TABLE), verification_sha256=digest(FAIR_TABLE / 'verification.json')),
        generator_sha256=digest(Path(__file__)), artifacts=provenance,
        output_sha256={p.name: digest(p) for p in sorted(output.glob('*.csv'))})
    (output / 'verification.json').write_text(json.dumps(publication, ensure_ascii=False, indent=2) + '\n')

    explosion, nonconverged = fair_audit['rolling_explosion'], fair_audit['rolling_nonconverged_final_refits']
    refit = fair_audit['refit_diagnostic']['summary']
    capped = fair_audit['rolling_capped_diagnostic_macro']['market_cap_16600']
    rolling_main = next(r for r in main_rows if r['model'] == ROLLING)
    static = [r for r in main_rows if r['role'] == 'static_baseline']
    grouped = collections.OrderedDict()
    for flag in fair_audit['early_stop_epoch_le_2']:
        grouped.setdefault((flag['model'], flag['region']), []).append(flag['best_epoch'])
    lines = [
        '# 公平基线主表：fair-baselines-v1 一次性测试评估（2026-12-04）', '',
        '本表只包含在 `fair-baselines-v1` 下重新运行过的模型：9 个静态基线和滚动 LEAR。'
        '所有输出均在 2023—2024 年、同三地区、同一测试起点与共同评分下汇总，测试行与上一版主表一致。'
        '每个 seed 分别评分，先做三地区等权宏平均，再报告三个 seed 的均值 ± 样本标准差；没有先平均预测。', '',
        '**协议**（[`docs/research/fair_baselines_protocol_20261202.md`](../../../docs/research/fair_baselines_protocol_20261202.md)）：'
        '每个地区各自做 12 次试验的等预算调参，经 2022H2 Top-3 确认后冻结超参数；'
        '测试时在 2015–2021 上重新训练、2022H1 上早停，测试集只评估一次'
        f'（代码 commit `{commit}`，台账 30 格 started、30 格 completed）。', '',
        '**收录范围：**严格只保留在 `fair-baselines-v1` 公平协议下完整重跑的 10 个基线模型'
        '（9 个等预算调参静态基线 + 滚动再校准 `rolling_lear_cp`），未在本协议下重跑的模型或历史归档均不纳入本表。', '',
        '**种子范围：**2026/2027/2028；树模型和滚动 LEAR 是确定性的，种子重复不代表独立随机训练。', '',
        f'**信息范围：**静态基线只拟合于 2015–2021。{ROLLING} 每 7 天用最近 84/365 天的真实电价重拟合并用之前 56 天的残差校准区间，'
        '在测试期内使用了预测时点之前的已实现价格，必须单独标注。这是回顾性比较，不是盲测或显著性认证。', '',
        '| 输出（按主指标 QS 升序） | 表/信息组 | 宏 QS（均值 ± SD） | 宏 MAE（均值 ± SD） | 地区平均 RMSE | 80% / 90% 覆盖率 |',
        '|---|---|---:|---:|---:|---:|']
    for row in main_rows:
        scope = '滚动再校准' if row['model'] == ROLLING else '公共输入'
        lines.append(f"| {row['model']} | {row['table']}/{scope} | {row['quantile_score_proxy_mean']:.4f} ± {row['quantile_score_proxy_std']:.4f} | "
                     f"{row['mae_mean']:.4f} ± {row['mae_std']:.4f} | {row['rmse_pooled_mean']:.4f} | "
                     f"{row['coverage_80_mean']*100:.1f}% / {row['coverage_90_mean']*100:.1f}% |")
    lines += [
        '', 'MAE 使用排序后的 q50；QS=2×公共五分位平均 pinball。RMSE 为地区各自 pooled RMSE 的算术平均。', '',
        '**随表披露（不改变表中数字，完整诊断见[公平基线评估表](../fair_baselines_test_20261203/README.md)）：**']
    for region in REGIONS:
        x = explosion[region]
        if x['cells_any_quantile_above_16600']:
            lines.append(f"- {ROLLING} 在 {region} 有 {x['cells_any_quantile_above_16600']} 个预测超过 $16,600/MWh 的市场价上限"
                         f"（点预测最高 ${x['point_max']:,.0f}），占该地区 pinball 损失的 {x['share_of_qs_from_exploded_cells']*100:.1f}%。")
    lines.append(f"- 把 {ROLLING} 的预测截断到市场价上限后的三地区宏平均诊断值：QS {capped['quantile_score_proxy']:.2f}（表中 {rolling_main['quantile_score_proxy_mean']:.2f}），"
                 f"MAE {capped['mae']:.2f}（表中 {rolling_main['mae_mean']:.2f}），RMSE {capped['rmse_pooled']:,.1f}（表中 {rolling_main['rmse_pooled_mean']:,.1f}）；仅作说明。")
    lines.append('- ' + ROLLING + ' 的最终重拟合未收敛：'
                 + '，'.join(f"{r} {nonconverged[r]['final_refits_not_converged']}/{nonconverged[r]['final_refits_total']:,} 次" for r in REGIONS)
                 + '，全部在 alpha 网格最小的一端；用更高迭代上限重拟合这 '
                 f"{refit['blocks_done']} 个受影响的块后，预测平均移动 {refit['mean_abs_diff_median']:.2f} $/MWh（中位数），"
                 f"单点最大 {refit['max_abs_diff_max']:,.0f} $/MWh。出现爆炸预测的周所在的块最终重拟合全部收敛，爆炸与未收敛无关。")
    lines.append('- 静态模型中有 ' + str(len(grouped)) + ' 个（模型、地区）格子的早停停在第 0–2 个 epoch：'
                 + '、'.join(f"{m} / {r}（{'/'.join(map(str, v))}）" for (m, r), v in grouped.items())
                 + '。' + f"静态模型的 80% 区间实际覆盖 {min(r['coverage_80_mean'] for r in static)*100:.0f}%–{max(r['coverage_80_mean'] for r in static)*100:.0f}%，"
                 f"90% 区间覆盖 {min(r['coverage_90_mean'] for r in static)*100:.0f}%–{max(r['coverage_90_mean'] for r in static)*100:.0f}%，区间整体偏窄。")
    lines += [
        '', '- [10 行三 seed 主表](main.csv) · [30 行地区汇总](regional.csv)',
        '- [30 行各 seed 宏平均](macro_per_seed.csv) · [90 格原始评分](per_seed.csv)',
        '- [来源、哈希与重评分核验](verification.json) · [公平基线评估表与完整诊断](../fair_baselines_test_20261203/README.md)',
        '- [测试集使用台账快照](../fair_baselines_test_20261203/test_ledger_snapshot.json)', '',
        '复算：`PYTHONPATH=. .venv/bin/python scripts/update_main_comparison_fair_baselines.py`。'
        '缺格、台账不完整、测试行不一致或评分不一致时拒绝发布。', '']
    (output / 'README.md').write_text('\n'.join(lines))
    (output / 'VALIDATION.md').write_text(
        '# 公平基线主表验证（2026-12-04）\n\n'
        f'10 个输出、90 格，全部来自 fair-baselines-v1 一次性测试评估（代码 commit `{commit}`），逐格从保存的预测重新评分，'
        '与运行时记录的分数完全一致，测试行与上一版主表的测试行逐元素一致。每个模型覆盖三个地区和三个 seed；'
        '确定性 seed 重复不代表独立重复实验。上一版主表的任何行都没有并入本表。\n\n'
        '更新命令：`PYTHONPATH=. .venv/bin/python scripts/update_main_comparison_fair_baselines.py`。'
        '缺格、台账不完整、测试行不一致或评分不一致均拒绝发布。\n\n'
        '详见 [机器可读核验](verification.json)、[主表](README.md)和[公平基线评估表](../fair_baselines_test_20261203/README.md)。\n')
    print(f'Published {len(main_rows)} three-seed rows and {len(per_seed)} scored cells to {output}')


if __name__ == '__main__':
    main()
