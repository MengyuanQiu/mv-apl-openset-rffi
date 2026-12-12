"""Read frozen P3.2 evidence; write an audit JSON without changing results."""
from __future__ import annotations
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from tools.run_round2_p3_arpl_style import verify_manifest, _paired_against_mvapl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Article/revision_materials/round2_results/p3'

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def main():
    freeze = verify_manifest(ROOT / 'configs/generated/round2_p3/p3_2_arpl_style_manifest_v1.json')
    manifest = json.loads((OUT / 'round2_p3_2_arpl_style_results_manifest_v1.json').read_text())
    for rel, expected in manifest['output_hashes'].items():
        assert digest(ROOT / rel) == expected, rel
    metrics = ['scorer_known_acc', 'open_set_AUROC', 'open_set_FPR95', 'open_set_EER', 'oscr']
    detail = read(OUT / 'round2_p3_2_arpl_style_detail_v1.csv')
    assert len(detail) == 648
    keys = [(r['split_id'], int(r['seed']), r['source_heldout_view'], r['setting'], r['query_view'], r['scorer']) for r in detail]
    assert len(set(keys)) == 648
    for r in detail:
        assert int(r['known_query_count']) == 1200 and int(r['unknown_query_count']) == 800
        assert all(np.isfinite(float(r[m])) and 0 <= float(r[m]) <= 1 for m in metrics)
    elapsed = []
    cache_rows = []
    for run in freeze['expected_runs']:
        cp = ROOT / run['checkpoint']
        assert digest(cp) == manifest['checkpoint_hashes'][run['checkpoint']]
        summary = json.loads((cp.parent / 'summary.json').read_text())
        resolved = json.loads((cp.parent / 'resolved_run.json').read_text())
        history = read(cp.parent / 'history.csv')
        assert summary['status'] == 'PASS' and summary['final_epoch'] == 200 and summary['optimizer_updates'] == 8400
        assert [int(r['epoch']) for r in history] == list(range(1, 201))
        assert all(int(r['updates']) == int(r['epoch']) * 42 for r in history)
        assert all(np.isfinite(float(r['train_loss'])) for r in history)
        assert run['heldout_view'] not in resolved['train_views']
        assert not set(resolved['known_devices']) & set(resolved['unknown_devices'])
        assert all(resolved['formal_environment']['checks'].values())
        result = json.loads((ROOT / run['evaluation']).read_text())
        assert result['status'] == 'PASS' and result['checkpoint_sha256'] == digest(cp)
        assert result['counts'] == {'prototype': 240, 'known_validation': 1440, 'rows': 12}
        cache_rows.extend(result['rows'])
        elapsed.append(summary['elapsed_sec'])
    cache = {(r['split_id'], int(r['seed']), r['source_heldout_view'], r['setting'], r['query_view'], r['scorer']): r for r in cache_rows}
    assert len(cache) == 648
    for key, row in zip(keys, detail):
        assert all(abs(float(row[m]) - cache[key][m]) < 1e-12 for m in metrics)
    mv = [r for r in read(OUT / 'round2_p3_scorer_decomposition_detail_v1.csv') if r['method_scorer'] == 'MVAPL_cosine']
    groups = defaultdict(list)
    for r in detail + mv:
        groups[(r['setting'], r['encoder'], r['scorer'], r['split_id'], int(r['seed']), r['source_heldout_view'])].append(r)
    summary_groups = defaultdict(list)
    for key, rows in groups.items():
        assert len(rows) == (1 if key[0] == 'Main' else 5)
        summary_groups[key[:3]].append([np.mean([float(r[m]) for r in rows]) for m in metrics])
    errors = []
    for r in read(OUT / 'round2_p3_2_arpl_style_summary_v1.csv'):
        values = np.asarray(summary_groups[(r['setting'], r['encoder'], r['scorer'])])
        assert len(values) == 54
        for i, m in enumerate(metrics):
            errors.extend([abs(float(r[m+'_mean']) - values[:, i].mean()), abs(float(r[m+'_std']) - values[:, i].std(ddof=1))])
    assert max(errors) < 1e-12
    paired, _ = _paired_against_mvapl(detail + mv, 10000)
    saved = read(OUT / 'round2_p3_2_arpl_style_paired_v1.csv')
    errors_pair = []
    for a, b in zip(paired, saved):
        assert (a['setting'], a['comparison'], a['metric']) == (b['setting'], b['comparison'], b['metric'])
        for k in ('raw_delta', 'raw_ci95_low', 'raw_ci95_high', 'favorable_ci95_low', 'favorable_ci95_high'):
            errors_pair.append(abs(a[k] - float(b[k])))
    assert len(paired) == len(saved) == 20 and max(errors_pair) < 1e-12
    views = []
    for setting in ('Main', 'Stress'):
        for view in sorted({r['query_view'] for r in detail if r['setting'] == setting}):
            values = {}
            for method in ('ARPL_native', 'ARPL_cosine', 'MVAPL_cosine'):
                rows = [r for r in detail + mv if r['setting'] == setting and r['query_view'] == view and r['method_scorer'] == method]
                values[method] = {m: float(np.mean([float(r[m]) for r in rows])) for m in metrics}
            views.append({'setting': setting, 'view': view, 'means': values})
    report = {'status': 'PASS', 'runs': 54, 'detail_rows': 648, 'epochs_per_run': 200, 'updates_per_run': 8400, 'summary_max_error': max(errors), 'paired_recompute_max_error': max(errors_pair), 'elapsed_seconds_median': float(np.median(elapsed)), 'elapsed_seconds_sum': float(sum(elapsed)), 'timing_note': 'Concurrent run elapsed times; not isolated training cost.', 'views': views, 'scope': 'Artifact integrity and statistical recomputation; no raw-score re-inference or proof of independent device populations.'}
    (OUT / 'round2_p3_2_audit_v1.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'views'}, indent=2))
    for v in views:
        a, b = v['means']['MVAPL_cosine'], v['means']['ARPL_cosine']
        print(v['setting'], v['view'], 'MV-minus-ARPL-cosine', {m: round(a[m]-b[m], 5) for m in metrics})

if __name__ == '__main__':
    main()
