"""Evaluate the zoo (+ reference models) on toy, real and missing-sweep tasks. Long-format CSVs -> results/.

  python 02_evaluate.py --suites toy real sweep
Every nano model that has weights (any seed) is evaluated. Splits depend only on the task seed, so all
models see identical train/test data.
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import tasks
from zoo import ALL_MODELS, INDICATORS, RESULTS, WEIGHTS, ZooClassifier, device, load_model


def available():
    out = []
    for m in ALL_MODELS:
        for s in range(10):
            if (WEIGHTS / f'{m}_s{s}.pt').exists():
                out.append((m, s))
    return out


def build_predictors(dev):
    """name -> (model_id, seed, fn(X_tr, y_tr, X_te) -> p1). Nano models plus two references."""
    preds = {}
    for m, s in available():
        net = load_model(m, s, dev)
        ind = INDICATORS[m]
        preds[(m, s)] = (lambda X_tr, y_tr, X_te, net=net, ind=ind:
                         ZooClassifier(net, dev, ind).fit(X_tr, y_tr).predict_proba(X_te)[:, 1])
    preds[('ref_hgb', 0)] = tasks.ref_hgb
    preds[('ref_logreg', 0)] = tasks.ref_logreg
    return preds


def auc_acc(y_te, p):
    pred = (p > 0.5).astype(int)
    return roc_auc_score(y_te, p), float((pred == y_te).mean())


def run_toy(preds, draws=20):
    rows = []
    for name, n_train in itertools.product(tasks.TOY, [40, 80]):
        for d in range(draws):
            rng = np.random.default_rng(1000 * d + n_train + 7919 * tasks.TOY.index(name))
            X_tr, y_tr, X_te, y_te = tasks.toy_split(name, n_train, rng)
            for (m, s), fn in preds.items():
                auc, acc = auc_acc(y_te, fn(X_tr, y_tr, X_te))
                rows.append(dict(task=name, n_train=n_train, draw=d, model=m, seed=s, auc=auc, acc=acc))
    return pd.DataFrame(rows)


def prep_real(X, y, tr, te):
    cols = tasks.select_features(X[tr], y[tr])
    return X[tr][:, cols], y[tr], X[te][:, cols], y[te]


def run_real(preds, n_splits=10):
    rows = []
    for name in list(tasks.COMPLETE) + list(tasks.WITH_NAN):
        X, y = tasks.load_real(name)
        has_nan = bool(np.isnan(X).any())
        for k, (tr, te) in enumerate(tasks.real_splits(X, y, seed=0, n_splits=n_splits)):
            X_tr, y_tr, X_te, y_te = prep_real(X, y, tr, te)
            for (m, s), fn in preds.items():
                auc, acc = auc_acc(y_te, fn(X_tr, y_tr, X_te))
                rows.append(dict(task=name, has_nan=has_nan, split=k, model=m, seed=s, auc=auc, acc=acc))
        print(f'  real: {name} done', flush=True)
    return pd.DataFrame(rows)


def run_sweep(preds, rates=(0, .1, .2, .3, .4, .5), n_splits=5):
    rows = []
    for name in ['diabetes', 'blood-transfusion', 'banknote', 'ilpd', 'heart-statlog', 'wdbc']:
        X, y = tasks.load_real(name)
        for k, (tr, te) in enumerate(tasks.real_splits(X, y, seed=1, n_splits=n_splits)):
            X_tr, y_tr, X_te, y_te = prep_real(X, y, tr, te)
            for mech, rate in itertools.product(['mcar', 'mnar', 'mnar_mid'], rates):
                rng = np.random.default_rng(k * 31 + int(rate * 100))
                full = tasks.knock_out(np.vstack([X_tr, X_te]), rate, mech, rng)
                Xk_tr, Xk_te = full[:len(X_tr)], full[len(X_tr):]
                for (m, s), fn in preds.items():
                    auc, _ = auc_acc(y_te, fn(Xk_tr, y_tr, Xk_te))
                    rows.append(dict(task=name, split=k, mech=mech, rate=rate, model=m, seed=s, auc=auc))
        print(f'  sweep: {name} done', flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--suites', nargs='+', default=['toy', 'real', 'sweep'])
    a = ap.parse_args()
    dev = device()
    RESULTS.mkdir(exist_ok=True)
    preds = build_predictors(dev)
    print(f'{len(preds)} predictors on {dev}: {sorted({m for m, _ in preds})}')
    for suite, fn in [('toy', run_toy), ('real', run_real), ('sweep', run_sweep)]:
        if suite in a.suites:
            t = time.time()
            df = fn(preds)
            df.to_csv(RESULTS / f'{suite}.csv', index=False)
            print(f'{suite}: {len(df)} rows in {time.time() - t:.0f}s -> results/{suite}.csv', flush=True)
