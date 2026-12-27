"""Student-run final evaluation. Predictions and scoring are separate entry points."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import statistics
import tempfile
from pathlib import Path

import provider_fusion_attribution as fusion
from prepare_provider_data import digest, write_json

PROJECT = Path(__file__).resolve().parents[1]
PROTOCOL = 'provider_holdout_v1.txt'
PROTOCOL_SHA = 'ec9ebe0fbc7efe7b14ffcbf1be8e10859db0fbb372a0c378bd5eadf1686689b8'
SEEDS = (42, 43, 44)
CONTRASTS = (('C', 'A'), ('B', 'A'), ('D', 'A'), ('C', 'B'), ('C', 'D'))


def read_context(project):
    rules = project / 'research/protocols' / PROTOCOL
    if digest(rules) != PROTOCOL_SHA:
        raise ValueError('留出评价协议与冻结版本不一致')
    cfg, old, base, neural, _, versions = fusion.load_context(
        project / 'research/protocols/provider_fusion_attribution_v1.json', project)
    data, inputs, labels, dev, test, edges = fusion.cv.load_development(project, old, base)
    plan = {'folds': [{'fold': 1, 'train_ids': sorted(dev), 'validation_ids': sorted(test)}]}
    role, = fusion.inner_plan(plan, labels, fraction=cfg['inner_fraction'], seed=cfg['inner_seed'])
    if tuple(len(role[key]) for key in ('fit_ids', 'inner_ids', 'outer_ids')) != (3678, 920, 812):
        raise ValueError('拟合、选择、留出机构数量异常')
    return cfg, base, neural, versions, data, inputs, labels, edges, role


def score_paths():
    yield 'A', None, 'fit/A.csv'
    for seed in SEEDS:
        for network, group in fusion.FUSION_GROUPS.items():
            yield group, seed, f'fit/seed_{seed}/{network}/outer_fusion.csv'


def load_scores(directory, role, providers):
    return {(group, seed): fusion.read_scores(directory / name, role['outer_ids'], providers)
            for group, seed, name in score_paths()}


def evidence(directory, inputs, role, versions):
    paths = [name for _, _, name in score_paths()]
    paths.extend(['fit/roles.json', 'fit/fit_records.json', 'fit/preprocessing.json', PROTOCOL])
    if json.loads((directory / 'fit/roles.json').read_text()) != role:
        raise ValueError('留出角色与冻结划分不一致')
    if digest(directory / PROTOCOL) != PROTOCOL_SHA:
        raise ValueError('本次运行保存的协议有变更')
    return {'files_sha256': {name: digest(directory / name) for name in paths},
            'inputs_sha256': inputs['accessed'], 'package_versions': versions}


def lock_predictions(directory, context, rules):
    cfg, base, neural, versions, _, inputs, labels, edges, role = context
    pairs = [(a, b) for a, b, _ in edges['shared_patient']]
    xgb = next(model for model in base['models'] if model['id'] == 'xgb')
    with tempfile.TemporaryDirectory(dir=directory, prefix='preparing_') as tmp:
        stage = Path(tmp) / 'prepared'
        stage.mkdir()
        (stage / PROTOCOL).write_bytes(rules.read_bytes())
        fusion.fit_fold(inputs['matrix'], pairs, role, [labels[i] for i in role['fit_ids']],
                        [labels[i] for i in role['inner_ids']], inputs['providers'], xgb,
                        neural, cfg['seeds'], cfg['alpha_grid'], stage / 'fit')
        load_scores(stage, role, inputs['providers'])
        write_json(stage / 'manifest.json', evidence(stage, inputs, role, versions))
        stage.rename(directory / 'predictions')


def read_test_targets(data, manifest, ids):
    # The only point in this program that opens the held-out target file.
    raw = (data / 'test/labels.csv').read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest['output_sha256']['test/labels.csv']:
        raise ValueError('测试标签与原始准备记录不一致')
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    if reader.fieldnames != ['node_index', 'target']:
        raise ValueError('测试标签列异常')
    rows = list(reader)
    if any(None in row or row['target'] not in ('0', '1') for row in rows):
        raise ValueError('测试标签存在无效值')
    by_id = {int(row['node_index']): int(row['target']) for row in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids) or set(by_id.values()) != {0, 1}:
        raise ValueError('测试标签与锁定的机构不匹配')
    return [by_id[i] for i in ids]


def summarize(scores, targets):
    from sklearn.metrics import average_precision_score
    aps = {key: float(average_precision_score(targets, values)) for key, values in scores.items()}

    def value(group, seed):
        return aps[group, None if group == 'A' else seed]

    per_seed = {s: {g: value(g, s) for g in 'BCD'} for s in SEEDS}
    mean_ap = {'A': aps['A', None]}
    mean_ap.update({g: statistics.fmean(value(g, s) for s in SEEDS) for g in 'BCD'})
    comparisons = {}
    for left, right in CONTRASTS:
        delta = {s: value(left, s) - value(right, s) for s in SEEDS}
        comparisons[left + '-' + right] = {
            'per_seed': delta, 'mean': statistics.fmean(delta.values()),
            'negative': sum(x < 0 for x in delta.values()), 'ties': sum(x == 0 for x in delta.values()),
            'positive': sum(x > 0 for x in delta.values())}
    return {'providers': len(targets), 'mean_ap': mean_ap, 'per_seed_ap': per_seed,
            'paired_ap_differences': comparisons}


def run(action, project=PROJECT):
    directory = project / 'outputs/provider_holdout_v1'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('已有留出任务正在运行，请等待完成。') from None
        predictions = directory / 'predictions'
        result = directory / 'evaluation.json'
        reveal = directory / 'evaluation_manifest.sha256'
        if result.exists():
            print(f'留出评价已完成，原结果保存在 {result}')
            return
        if action == 'evaluate' and not predictions.is_dir():
            raise ValueError('请先执行 predict 锁定十套预测。')
        if action == 'predict' and reveal.exists() and not predictions.is_dir():
            raise ValueError('已开始留出评价，必须恢复原预测文件。')
        context = read_context(project)
        _, _, _, versions, data, inputs, _, _, role = context
        if action == 'predict' and not predictions.is_dir():
            lock_predictions(directory, context, project / 'research/protocols' / PROTOCOL)
        manifest_path = predictions / 'manifest.json'
        if evidence(predictions, inputs, role, versions) != json.loads(manifest_path.read_text()):
            raise ValueError('预测文件、输入或运行配置与锁定记录不同')
        scores = load_scores(predictions, role, inputs['providers'])
        if action == 'predict':
            print(f"十套预测已锁定并核对，每套 {len(role['outer_ids'])} 家。测试标签未读取。\n{manifest_path}")
            return
        signature = digest(manifest_path)
        if reveal.exists() and reveal.read_text().strip() != signature:
            raise ValueError('必须使用首次评价时锁定的预测')
        if not reveal.exists():
            (directory / 'pending.sha256').write_text(signature + '\n')
            (directory / 'pending.sha256').replace(reveal)
        targets = read_test_targets(data, inputs['manifest'], role['outer_ids'])
        summary = summarize(scores, targets)
        summary['prediction_manifest_sha256'] = signature
        draft = directory / 'evaluation.tmp'
        write_json(draft, summary)
        draft.replace(result)
        for group, ap in summary['mean_ap'].items():
            print(f'{group} AP {ap:.4f}')
        for pair, stats in summary['paired_ap_differences'].items():
            print(f"{pair} {stats['mean']:+.4f}，低/平/高种子数 {stats['negative']}/{stats['ties']}/{stats['positive']}")
        print(f'完整精度与逐种子明细：{result}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['predict', 'evaluate'])
    run(parser.parse_args().action)
