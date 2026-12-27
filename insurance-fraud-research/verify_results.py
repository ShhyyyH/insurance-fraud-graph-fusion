"""Recalculate paper summaries from stored aggregate metrics. Standard library only."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
DEV = ROOT / 'reference/fusion'
BASE = ROOT / 'reference/baselines'
FOLDS = range(1, 6)
SEEDS = (42, 43, 44)
NETS = {'B': 'M48', 'C': 'G32', 'D': 'M32'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(actual, expected, key):
    if not isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError(f'{key}: {actual} != {expected}')


def selection(record):
    checkpoints = record['inner_checkpoints']
    if [int(r['epoch']) for r in checkpoints] != list(range(10, 201, 10)):
        raise ValueError('Unexpected validation epochs or fusion grid')
    best = max(checkpoints, key=lambda r: float(r['validation_ap']))
    fit = record['fit_record']
    check(int(best['epoch']), fit['best_epoch'], 'epoch')
    check(float(best['validation_ap']), fit['best_validation_ap'], 'checkpoint AP')
    selected = record['fusion_selection']
    candidates = selected['candidates']
    if [r['alpha'] for r in candidates] != [k/20 for k in range(21)]:
        raise ValueError('Unexpected validation epochs or fusion grid')
    winner = max(candidates, key=lambda r: r['inner_ap'])
    check(winner['alpha'], selected['alpha'], 'alpha')
    check(winner['inner_ap'], selected['inner_ap'], 'inner AP')
    return selected


def main():
    raw = rows(BASE / 'fold_metrics.csv')
    for row in read(BASE / 'summary.json')['configurations']:
        if row['variant'] != 'own':
            continue
        model = row['model']
        values = [float(r['ap']) for r in raw if r['model'] == model and r['variant'] == 'own']
        check(len(values), 5, model)
        check(mean(values), row['ap']['mean'], model)
        check(stdev(values), row['ap']['sd'], model)
        print(f'Table 2  {model:4} {mean(values):.4f} +/- {stdev(values):.4f}')

    data = read(DEV / 'fold_evaluation.json')
    ap = {(r['fold'], r['seed'], r['group']): r['ap'] for r in data}
    check(len(ap), len(data), 'unique fold scores')
    hold = read(ROOT / 'reference/holdout_evaluation.json')
    ref = read(DEV / 'summary.json')
    summary = {r['group']: r for r in ref['configurations']}
    pairs = {r['comparison']: r for r in ref['paired_ap_differences']}
    fold_scores = {'A': [ap[k, None, 'A'] for k in FOLDS]}
    records = read(ROOT / 'reference/selection_records.json')
    validation = {}
    weights = []
    for group, network in NETS.items():
        fold_scores[group] = [mean(ap[k, s, group] for s in SEEDS) for k in FOLDS]
        check(mean(hold['per_seed_ap'][str(s)][group] for s in SEEDS), hold['mean_ap'][group], group)
        selections = [selection(records['development'][f'fold_{k}/seed_{s}/{network}']) for k in FOLDS for s in SEEDS]
        if group == 'C':
            weights = [v['alpha'] for v in selections]
        inner = [selection(records['final'][f'seed_{s}/{network}']) for s in SEEDS]
        validation[group] = (mean(v['inner_ap'] for v in selections), mean(v['inner_ap'] for v in inner))
    for g, vals in fold_scores.items():
        check(mean(vals), summary[g]['mean'], g)
        check(stdev(vals), summary[g]['sd'], g)
        print(f'Table 3  {g}    {mean(vals):.4f} +/- {stdev(vals):.4f}')
    for seed in SEEDS:
        for g in 'BD':
            diff = [ap[k, seed, 'C'] - ap[k, seed, g] for k in FOLDS]
            print(f'Table 4  {seed} C-{g} {mean(diff):+.4f}  negative {sum(x < 0 for x in diff)}/5')
    print(f'Sec 4.4  C  n={len(weights)}, min={min(weights):.2f}, median={median(weights):.2f}, '
          f'max={max(weights):.2f}, alpha=1: {weights.count(1)}')
    for name in ('C-B', 'C-D', 'C-A', 'B-A', 'D-A'):
        g, h = name.split('-')
        differences = [x-y for x, y in zip(fold_scores[g], fold_scores[h])]
        for i, x in enumerate(differences):
            check(x, pairs[name]['per_fold'][i], name)
        held = hold['mean_ap'][g] - hold['mean_ap'][h]
        check(held, hold['paired_ap_differences'][name]['mean'], name)
        print(f'Table 5  {name}   development {mean(differences):+.4f}   holdout {held:+.4f}')
    print('Selection AP (descriptive only). Development inner mean / final inner mean / holdout mean')
    for g, (dev, final) in validation.items():
        print(f'{g}   {dev:.4f}   {final:.4f}   {hold["mean_ap"][g]:.4f}')


if __name__ == '__main__':
    main()
