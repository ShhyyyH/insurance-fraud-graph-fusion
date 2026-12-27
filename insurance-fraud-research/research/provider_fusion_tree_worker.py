"""Isolated XGBoost worker. No torch imports and no outer/inner targets."""
import argparse
import json
import time
from pathlib import Path


def run(request_path):
    import joblib
    import numpy as np
    from threadpoolctl import threadpool_limits
    from provider_baselines import make_model
    from prepare_provider_data import write_json
    request_path = Path(request_path)
    cfg = json.loads(request_path.read_text())
    with np.load(request_path.parent / cfg['arrays'], allow_pickle=False) as arrays:
        if set(arrays.files) != {'own', 'fit_ids', 'fit_targets', 'score_ids'}:
            raise ValueError('树模型输入只能含拟合标签和待评分索引')
        own, ids, y, score_ids = [arrays[k].copy() for k in ['own', 'fit_ids', 'fit_targets', 'score_ids']]
    if (own.ndim != 2 or own.shape[1] != 18 or not np.isfinite(own).all()
            or len(ids) != len(y) or set(y.tolist()) != {0, 1}
            or len(set(ids.tolist())) != len(ids) or len(set(score_ids.tolist())) != len(score_ids)
            or set(ids.tolist()) & set(score_ids.tolist())
            or any(i < 0 or i >= len(own) for i in [*ids, *score_ids])):
        raise ValueError('树模型拟合角色或输入异常')
    if cfg['specification']['id'] != 'xgb':
        raise ValueError('只允许固定XGBoost')
    model, params = make_model(cfg['specification'], y)
    start = time.perf_counter()
    with threadpool_limits(limits=2):
        model.fit(own[ids], y)
        scores = model.predict_proba(own[score_ids])[:, list(model.classes_).index(1)]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('树模型评分异常')
    joblib.dump({'classifier': model, 'feature_count': 18}, request_path.parent / 'model.joblib')
    restored = joblib.load(request_path.parent / 'model.joblib')['classifier']
    with threadpool_limits(limits=2):
        replay = restored.predict_proba(own[score_ids])[:, list(restored.classes_).index(1)]
    if not np.allclose(replay, scores, atol=1e-12, rtol=0):
        raise ValueError('保存的树模型不能重现评分')
    np.savez(request_path.parent / 'scores.npz', node_index=score_ids, score=scores)
    write_json(request_path.parent / 'fit_record.json', {
        'effective_parameters': params, 'fit_seconds': time.perf_counter() - start,
        'fit_node_indices': ids.tolist(), 'target_role': 'inner_fit_only',
        'outer_labels_used_for_fit': False, 'torch_imported': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('request', type=Path)
    run(parser.parse_args().request)
