"""Export zoo weights for the browser playground and write PyTorch parity fixtures.

  python 04_export_web.py --models M1_control M2_periodic M3_steps M4_missing --seed 0
docs/weights/<id>.bin (float32, state_dict order) + <id>.json manifest; docs/test/fixtures.json holds
reference logits computed with the real PyTorch model on tasks with NaN cells (checked by parity.test.mjs).
"""
import argparse
import json

import numpy as np
import torch

from prior import impute_and_indicate
from zoo import INDICATORS, ROOT, WEIGHTS, load_model

DOCS = ROOT / 'docs'


def export(model_id, seed):
    sd = torch.load(WEIGHTS / f'{model_id}_s{seed}.pt', map_location='cpu')
    tensors, chunks, off = [], [], 0
    for name, t in sd.items():
        a = t.detach().float().numpy().ravel()
        tensors.append(dict(name=name, shape=list(t.shape), offset=off, length=int(a.size)))
        chunks.append(a)
        off += a.size
    (DOCS / 'weights').mkdir(parents=True, exist_ok=True)
    np.concatenate(chunks).astype('<f4').tofile(DOCS / 'weights' / f'{model_id}.bin')
    manifest = dict(id=model_id, indicators=INDICATORS[model_id], layers=3, seed=seed, tensors=tensors)
    (DOCS / 'weights' / f'{model_id}.json').write_text(json.dumps(manifest))
    return off * 4


def fixture(model_id, seed, rng):
    net = load_model(model_id, seed, 'cpu')
    n_tr, n_te, F = 40, 25, 2
    X = rng.normal(size=(n_tr + n_te, F)).astype(np.float32)
    y = ((X[:n_tr, 0] * X[:n_tr, 1] + 0.3 * rng.normal(size=n_tr)) > 0).astype(np.float32)
    Xn = X.copy()
    Xn[rng.random(Xn.shape) < 0.15] = np.nan
    with torch.no_grad():
        x = impute_and_indicate(torch.from_numpy(Xn)[None], n_tr, INDICATORS[model_id])
        logits = net((x, torch.from_numpy(y)[None]), train_test_split_index=n_tr)[0].numpy()
    j = lambda a: [[None if np.isnan(v) else float(v) for v in row] for row in a]
    return dict(F=F, ytrain=y.tolist(), Xtrain=j(Xn[:n_tr]), Xtest=j(Xn[n_tr:]), logits=logits.tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['M1_control', 'M2_periodic', 'M3_steps', 'M4_missing'])
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    fx = {}
    for m in a.models:
        nbytes = export(m, a.seed)
        fx[m] = fixture(m, a.seed, rng)
        print(f'{m}: {nbytes / 1e6:.2f} MB')
    (DOCS / 'test').mkdir(parents=True, exist_ok=True)
    (DOCS / 'test' / 'fixtures.json').write_text(json.dumps(fx))
    print('fixtures -> docs/test/fixtures.json')
