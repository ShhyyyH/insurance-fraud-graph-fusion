"""Student-run train-time relation controls; tests use handmade data only.

The per-fold fitter cannot accept outer targets. XGBoost runs without torch
in a separate process. No sealed test target path is opened or hashed.
"""
import argparse
import csv
import importlib.metadata
import json
import math
import statistics
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_provider_data import FEATURES, digest, write_csv, write_json
import provider_baselines as baseline
import provider_development_cv as cv

APPROVED_SHA = '6c3781e8b327297176c6c8cee39703fed4322504a196bc49133d8f6decf5caa5'
VARIANTS = (('M32', 32, ()), ('M48', 48, ()), ('G32', 32, ('shared_patient',)))
GROUPS = ('A', 'B', 'C', 'D', 'M32', 'M48', 'G32')
FUSION_GROUPS = {'M32': 'D', 'M48': 'B', 'G32': 'C'}
CONTRASTS = (('C', 'B'), ('C', 'D'), ('B', 'A'), ('D', 'A'), ('C', 'A'))


def load_context(protocol_path, project, expected_sha=APPROVED_SHA):
    project, protocol_path = Path(project), Path(protocol_path)
    if digest(protocol_path) != expected_sha:
        raise ValueError('融合归因规则不是已冻结版本')
    cfg = json.loads(protocol_path.read_text())
    if (cfg['version'] != 'provider_fusion_attribution_v1' or cfg['seeds'] != [42, 43, 44]
            or cfg['inner_fraction'] != .2 or cfg['inner_seed'] != 20261125
            or cfg['alpha_grid'] != [i / 20 for i in range(21)]):
        raise ValueError('归因对照固定设置异常')
    for name, expected in cfg['helpers_sha256'].items():
        if digest(Path(__file__).with_name(name)) != expected:
            raise ValueError('公共程序改变：' + name)
    for rel, expected in cfg['references_sha256'].items():
        if digest(project / rel) != expected:
            raise ValueError('设计或参照指纹改变：' + rel)
    old = json.loads((project / cfg['cv_protocol']).read_text())
    base = baseline.load_config(project / old['base_protocol'], old['base_protocol_sha256'])
    versions = {}
    # Do not call baseline.check_packages: it imports XGBoost into the torch process.
    for name, expected in {**base['package_versions'], 'torch': cfg['torch_version']}.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f'{name}版本{actual}与冻结版本{expected}不同')
        versions[name] = actual
    neural = json.loads((project / cfg['neural_protocol']).read_text())
    plan = json.loads((project / cfg['reference_plan']).read_text())
    return cfg, old, base, neural, plan, versions


def check_ids(values, count, name):
    if not values or any(type(i) is not int or not 0 <= i < count for i in values) or len(values) != len(set(values)):
        raise ValueError(name + '索引为空、重复或越界')


def check_targets(ids, targets, name):
    if len(ids) != len(targets) or set(targets) != {0, 1}:
        raise ValueError(name + '标签长度或类别异常')


def inner_plan(plan, labels, *, fraction=.2, seed=20261125):
    from sklearn.model_selection import StratifiedShuffleSplit
    result = []
    for fold in plan['folds']:
        ids = fold['train_ids']
        if len(ids) != len(set(ids)) or set(ids) & set(fold['validation_ids']):
            raise ValueError('外层角色重叠或重复')
        targets = [labels[i] for i in ids]
        split = StratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        fit, inner = next(split.split(ids, targets))
        fit_ids, inner_ids = [ids[int(j)] for j in fit], [ids[int(j)] for j in inner]
        check_targets(fit_ids, [labels[i] for i in fit_ids], '拟合区')
        check_targets(inner_ids, [labels[i] for i in inner_ids], '内层区')
        result.append({'fold': fold['fold'], 'fit_ids': fit_ids, 'inner_ids': inner_ids,
                       'outer_ids': list(fold['validation_ids'])})
    return result


def probabilities(values, count=None):
    import numpy as np
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or (count is not None and len(a) != count) or not len(a) or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
        raise ValueError('评分必须是对齐的有限概率')
    return a


def select_alpha(targets, tree, network, grid):
    from sklearn.metrics import average_precision_score
    y = list(targets)
    if set(y) != {0, 1} or list(grid) != sorted(set(grid)) or grid[0] != 0 or grid[-1] != 1:
        raise ValueError('融合内层标签或权重网格异常')
    t, n = probabilities(tree, len(y)), probabilities(network, len(y))
    rows = [{'alpha': float(a), 'inner_ap': float(average_precision_score(y, (1-a)*t+a*n))} for a in grid]
    selected = max(rows, key=lambda row: (row['inner_ap'], -row['alpha']))
    return {**selected, 'candidates': rows, 'selection_role': 'inner_only'}


def save_scores(path, ids, scores, providers):
    scores = probabilities(scores, len(ids))
    write_csv(path, ['node_index', 'Provider', 'score'], (
        {'node_index': i, 'Provider': providers[i], 'score': float(p)} for i, p in zip(ids, scores)))


def read_scores(path, ids, providers):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['node_index', 'Provider', 'score']:
            raise ValueError('评分表头异常')
        rows = list(reader)
    if [int(r['node_index']) for r in rows] != ids or [r['Provider'] for r in rows] != [providers[i] for i in ids]:
        raise ValueError('评分机构或顺序不一致')
    return probabilities([float(r['score']) for r in rows], len(ids))


def fit_tree(own, fit_ids, targets, score_ids, specification, output):
    import numpy as np
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / 'request_arrays.npz', own=own, fit_ids=fit_ids, fit_targets=targets, score_ids=score_ids)
    write_json(output / 'request.json', {'arrays': 'request_arrays.npz', 'specification': specification})
    subprocess.run([sys.executable, str(Path(__file__).with_name('provider_fusion_tree_worker.py')),
                    str(output / 'request.json')], check=True)
    with np.load(output / 'scores.npz', allow_pickle=False) as saved:
        if saved['node_index'].tolist() != score_ids:
            raise ValueError('树模型返回索引不一致')
        return probabilities(saved['score'].copy(), len(score_ids))


def fit_fold(raw, patient_pairs, roles, fit_targets, inner_targets, providers, specification,
             neural, seeds, grid, output, *, progress=print):
    """Only fit and inner targets accepted; no outer target argument."""
    import numpy as np
    import torch
    from sklearn.preprocessing import StandardScaler
    from provider_neural_baselines import RootMeanNetwork, mean_adjacency
    from provider_neural_selection import fit_selected
    output = Path(output)
    fit, inner, outer = [list(roles[k]) for k in ('fit_ids', 'inner_ids', 'outer_ids')]
    for name, ids in [('fit', fit), ('inner', inner), ('outer', outer)]: check_ids(ids, len(raw), name)
    if set(fit) & set(inner) or set(fit) & set(outer) or set(inner) & set(outer):
        raise ValueError('拟合、内层、外层机构必须互斥')
    check_targets(fit, fit_targets, '拟合')
    check_targets(inner, inner_targets, '内层')
    if raw.ndim != 2 or raw.shape[1] != 18 or not np.isfinite(raw[~np.isnan(raw)]).all():
        raise ValueError('输入必须为18项有限属性或缺失')
    output.mkdir(parents=True, exist_ok=False)
    medians, empty = baseline.fit_medians(raw[fit])
    own = baseline.impute(raw, medians)
    scaler = StandardScaler().fit(own[fit])
    scaled = scaler.transform(own).astype(np.float32)
    if not np.isfinite(scaled).all(): raise ValueError('标准化溢出')
    x = torch.tensor(scaled, dtype=torch.float32)
    adjacency = {'shared_patient': mean_adjacency(patient_pairs, len(raw))}
    write_json(output / 'roles.json', roles)
    write_json(output / 'preprocessing.json', {'fit_node_indices': fit, 'medians': medians.tolist(),
        'all_missing_fit_columns_filled_zero': empty, 'scaler_mean': scaler.mean_.tolist(),
        'scaler_scale': scaler.scale_.tolist(), 'feature_order': list(FEATURES), 'context': 'full_static_unlabeled'})
    progress('  T：独立进程拟合XGBoost，仅使用拟合区标签。')
    tscores = fit_tree(own, fit, fit_targets, inner + outer, specification, output / 'tree')
    ti, to = tscores[:len(inner)], tscores[len(inner):]
    save_scores(output / 'tree/inner_scores.csv', inner, ti, providers)
    save_scores(output / 'A.csv', outer, to, providers)
    records = []
    for seed in seeds:
        for name, width, relations in VARIANTS:
            progress(f'  seed={seed} / {name}：200轮上限配置；内层选轮次和融合权重。')
            folder = output / f'seed_{seed}' / name
            folder.mkdir(parents=True)
            architecture = {**neural['architecture'], 'hidden_dim': width, 'readout': f'Linear({width},1)'}
            training = {**neural['training'], 'seed': seed}
            epochs = list(range(10, 201, 10)) if training['epochs'] == 200 else [training['epochs']]
            fitted = fit_selected(x, adjacency if relations else {}, fit, fit_targets, inner, inner_targets,
                                  relations, architecture, training, epochs, progress=progress)
            expected_parameters = {'M32': 1697, 'M48': 3313, 'G32': 3297}[name]
            if fitted['record']['parameter_count'] != expected_parameters:
                raise ValueError('网络有效参数量与固定设计不符')
            ni = probabilities(fitted['best_scores'], len(inner))
            chosen = select_alpha(inner_targets, ti, ni, grid)
            # Constructing for replay cannot change any future fit's reset RNG streams.
            model = RootMeanNetwork(18, width, relations, architecture['dropout'])
            model.load_state_dict(fitted['best_state'])
            model.eval()
            with torch.no_grad():
                replay = torch.sigmoid(model(x, adjacency if relations else {})[inner]).tolist()
                no = probabilities(torch.sigmoid(model(x, adjacency if relations else {})[outer]).tolist(), len(outer))
            if not np.allclose(replay, ni, rtol=0, atol=1e-7):
                raise ValueError('选定轮次恢复后的内层评分不一致')
            alpha = chosen['alpha']
            save_scores(folder / 'inner_scores.csv', inner, ni, providers)
            save_scores(folder / 'outer_network.csv', outer, no, providers)
            save_scores(folder / 'outer_fusion.csv', outer, (1-alpha)*to+alpha*no, providers)
            torch.save(fitted['best_state'], folder / 'best_state.pt')
            torch.save(fitted['final_state'], folder / 'final_state.pt')
            write_json(folder / 'architecture.json', {'architecture': architecture, 'relations': list(relations),
                'parameter_count': fitted['record']['parameter_count'], 'feature_count': 18})
            write_json(folder / 'fit_record.json', {**fitted['record'], 'validation_role': 'inner_selection',
                'outer_labels_used_for_selection': False, 'no_refit': True})
            write_json(folder / 'fusion_selection.json', chosen)
            write_csv(folder / 'training_loss.csv', list(fitted['trace'][0]), fitted['trace'])
            write_csv(folder / 'inner_checkpoints.csv', list(fitted['curves'][0]), fitted['curves'])
            records.append({'seed': seed, 'network': name, 'group': FUSION_GROUPS[name],
                'alpha': alpha, 'best_epoch': fitted['record']['best_epoch'],
                'parameters': fitted['record']['parameter_count'], 'fit_seconds': fitted['record']['fit_seconds']})
    write_json(output / 'fit_records.json', records)
    return records


def expected_scores(output, roles, seeds):
    output = Path(output)
    result = []
    for fold in roles:
        folder = output / f"fold_{fold['fold']}"
        result.append((fold, None, 'A', folder / 'A.csv'))
        for seed in seeds:
            for name, _, _ in VARIANTS:
                base = folder / f'seed_{seed}' / name
                result.extend([(fold, seed, name, base / 'outer_network.csv'),
                               (fold, seed, FUSION_GROUPS[name], base / 'outer_fusion.csv')])
    return result


def evaluate_saved(output, roles, seeds, labels, providers):
    from sklearn.metrics import average_precision_score, roc_auc_score
    paths = expected_scores(output, roles, seeds)
    if not all(path.is_file() for _, _, _, path in paths):
        raise ValueError('所有折、种子、分支及融合评分保存后才能统一评价')
    result = []
    for fold, seed, group, path in paths:
        ids = fold['outer_ids']
        scores = read_scores(path, ids, providers)
        y = [labels[i] for i in ids]
        result.append({'fold': fold['fold'], 'seed': seed, 'group': group,
                       'ap': float(average_precision_score(y, scores)), 'roc_auc': float(roc_auc_score(y, scores))})
    return result


def summarize(rows, seeds, *, folds=5, threshold=.005, positive_folds=4):
    keyed = {(r['fold'], r['seed'], r['group']): r for r in rows}
    expected = {(f, None, 'A') for f in range(1, folds+1)} | {
        (f, s, g) for f in range(1, folds+1) for s in seeds for g in GROUPS if g != 'A'}
    if len(keyed) != len(rows) or set(keyed) != expected or len(seeds) != len(set(seeds)):
        raise ValueError('汇总缺少或重复折、种子及固定组')
    if any(not math.isfinite(r[k]) or not 0 <= r[k] <= 1 for r in rows for k in ('ap', 'roc_auc')):
        raise ValueError('汇总指标异常')
    means = {(f, g): statistics.fmean(keyed[f, s, g]['ap'] for s in seeds) if g != 'A'
             else keyed[f, None, 'A']['ap'] for f in range(1, folds+1) for g in GROUPS}
    def stats(values):
        return {'mean': statistics.fmean(values), 'sd': statistics.stdev(values) if len(values)>1 else None,
                'per_fold': values, 'n_folds': len(values)}
    configurations = [{'group': g, **stats([means[f, g] for f in range(1, folds+1)])} for g in GROUPS]
    differences = []
    for a, b in CONTRASTS:
        values = [means[f, a]-means[f, b] for f in range(1, folds+1)]
        differences.append({'comparison': a+'-'+b, **stats(values), 'positive_folds': sum(v>0 for v in values),
            'zero_folds': sum(v==0 for v in values), 'negative_folds': sum(v<0 for v in values)})
    gate = all(r['mean'] >= threshold and r['positive_folds'] >= positive_folds
               for r in differences if r['comparison'] in ('C-B','C-D','C-A'))
    return {'configurations': configurations, 'paired_ap_differences': differences,
        'screen_passed': gate, 'screen_mean_delta': threshold, 'screen_positive_folds': positive_folds,
        'screen_is_significance_or_novelty': False, 'sd_is_confidence_interval': False,
        'folds_are_independent': False, 'seeds_are_independent_data': False,
        'aggregation': 'mean per-seed AP within fold, then across folds; no probability ensemble',
        'test_evaluation': None, 'test_labels_read': False, 'automatic_expansion': False}


def run(protocol_path, project, output, *, expected_sha=APPROVED_SHA, progress=print):
    project, output = Path(project), Path(output)
    if output.exists(): raise FileExistsError('拒绝覆盖已有运行目录')
    cfg, old, base, neural, plan, versions = load_context(protocol_path, project, expected_sha)
    data, inputs, labels, dev, sealed, edges = cv.load_development(project, old, base)
    regenerated = cv.make_plan(dev, labels, sealed)
    if regenerated != plan: raise ValueError('原五折成员与重建结果不同')
    roles = inner_plan(plan, labels, fraction=cfg['inner_fraction'], seed=cfg['inner_seed'])
    specification = next(m for m in base['models'] if m['id'] == 'xgb')
    pairs = [(a,b) for a,b,_ in edges['shared_patient']]
    output.mkdir(parents=True, exist_ok=False)
    status = {'status': 'running', 'stage': 'fit', 'test_labels_read': False,
              'outer_labels_used_for_same_fold_selection': False, 'completed_folds': 0}
    status_path = output / 'run_status.json'
    write_json(status_path, status)
    try:
        (output / 'fusion_protocol.json').write_bytes(Path(protocol_path).read_bytes())
        for key in ('cv_protocol', 'neural_protocol', 'design_json', 'design_markdown'):
            (output / Path(cfg[key]).name).write_bytes((project / cfg[key]).read_bytes())
        (output / 'base_protocol.json').write_bytes((project / old['base_protocol']).read_bytes())
        write_json(output / 'outer_fold_plan.json', plan)
        write_json(output / 'inner_roles.json', roles)
        for role in roles:
            progress(f"\n第{role['fold']}/5折：拟合{len(role['fit_ids'])}家，内层{len(role['inner_ids'])}家，外层{len(role['outer_ids'])}家。")
            status['current_fold'] = role['fold']
            write_json(status_path, status)
            fit_fold(inputs['matrix'], pairs, role, [labels[i] for i in role['fit_ids']],
                [labels[i] for i in role['inner_ids']], inputs['providers'], specification, neural,
                cfg['seeds'], cfg['alpha_grid'], output / f"fold_{role['fold']}", progress=progress)
            status['completed_folds'] += 1
            write_json(status_path, status)
        status.update(stage='evaluate', all_predictions_saved=True)
        write_json(status_path, status)
        progress('\n全部50次拟合及外层评分已保存，统一评价；测试标签不读取。')
        results = evaluate_saved(output, roles, cfg['seeds'], labels, inputs['providers'])
        summary = summarize(results, cfg['seeds'])
        write_json(output / 'fold_evaluation.json', results)
        write_json(output / 'summary.json', summary)
        for name, expected in inputs['accessed'].items():
            if digest(data / name) != expected: raise ValueError('运行期间输入改变：'+name)
        # Repeat immutable reference, package and helper checks before marking complete.
        load_context(protocol_path, project, expected_sha)
        hashes = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*'))
                  if p.is_file() and p != status_path}
        write_json(output / 'run_manifest.json', {'date': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'python': sys.version, 'package_versions': versions, 'input_sha256': inputs['accessed'],
            'protocol_sha256': digest(protocol_path), 'helper_sha256': cfg['helpers_sha256'],
            'main_code_sha256': digest(Path(__file__)), 'output_sha256': hashes,
            'fits_completed': 50, 'test_labels_read': False, 'test_scores_written': False,
            'setting': 'already explored development pool; static transductive context',
            'limitations': cfg['limitations']})
        status.update(status='completed', stage='completed')
        return summary
    except BaseException as error:
        status.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        raise
    finally:
        write_json(status_path, status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description='融合归因固定对照：50次拟合，不读取测试标签')
    parser.add_argument('--protocol', type=Path, default=project/'research/protocols/provider_fusion_attribution_v1.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output = args.output or project/'outputs/provider_fusion_attribution_runs'/f'{stamp}_fusion_v1_{uuid.uuid4().hex[:8]}'
    try:
        print(f'本次融合归因输出目录：{output}', flush=True)
        result = run(args.protocol, project, output, progress=lambda s:print(s, flush=True))
        print('\n组别 / 五折平均AP / 标准差（先平均种子指标）')
        for row in result['configurations']: print(f"{row['group']} / {row['mean']:.4f} / {row['sd']:.4f}")
        print('\n比较 / 平均AP差 / 标准差 / 正、零、负折数')
        for row in result['paired_ap_differences']:
            print(f"{row['comparison']} / {row['mean']:+.4f} / {row['sd']:.4f} / {row['positive_folds']},{row['zero_folds']},{row['negative_folds']}")
        print('A=表格；B=表格+M48；C=表格+G32；D=表格+M32。')
        print('开发筛选：'+('满足' if result['screen_passed'] else '未满足')+'；不是显著性、新颖性或最终测试结论。')
        print('无论结果如何均不自动扩展，测试标签未读取。')
        print(f"完整记录：{output / 'summary.json'}")
    except KeyboardInterrupt:
        print('已中断，记录保留，不覆盖旧运行。', file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f'融合归因运行未完成：{error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
