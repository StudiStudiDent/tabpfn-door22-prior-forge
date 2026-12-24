"""Evaluation tasks: 2D toy generators, OpenML loaders, missing-value knock-out, reference models."""
import warnings

import numpy as np
from sklearn.datasets import make_circles, make_moons
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedShuffleSplit

from zoo import ROOT

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------- toy 2D tasks
TOY = ['moons', 'circles', 'xor', 'checkerboard', 'stripes', 'spiral']


def toy_data(name, n, rng):
    if name == 'moons':
        return make_moons(n, noise=0.15, random_state=int(rng.integers(1 << 30)))
    if name == 'circles':
        return make_circles(n, noise=0.08, factor=0.5, random_state=int(rng.integers(1 << 30)))
    if name == 'xor':
        X = rng.uniform(-1, 1, (n, 2))
        return X + rng.normal(0, 0.04, X.shape), ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    if name == 'checkerboard':
        X = rng.uniform(0, 4, (n, 2))
        return X, ((np.floor(X[:, 0]) + np.floor(X[:, 1])) % 2).astype(int)
    if name == 'stripes':
        X = rng.uniform(0, 1, (n, 2))
        return X, (np.floor(6 * X[:, 0]) % 2).astype(int)
    if name == 'spiral':
        t = np.sqrt(rng.uniform(0, 1, n)) * 3 * np.pi
        y = rng.integers(0, 2, n)
        r = t / (3 * np.pi)
        ang = t + np.pi * y
        X = np.c_[r * np.cos(ang), r * np.sin(ang)] + rng.normal(0, 0.03, (n, 2))
        return X, y
    raise ValueError(name)


def toy_split(name, n_train, rng, n_test=500):
    while True:
        X, y = toy_data(name, n_train + n_test, rng)
        X_tr, y_tr, X_te, y_te = X[:n_train], y[:n_train], X[n_train:], y[n_train:]
        if len(set(y_tr)) == 2 and len(set(y_te)) == 2:
            return X_tr.astype(np.float32), y_tr, X_te.astype(np.float32), y_te


# ---------------------------------------------------------------- real datasets (OpenML)
COMPLETE = {'diabetes': 37, 'blood-transfusion': 1464, 'banknote': 1462, 'ilpd': 1480,
            'heart-statlog': 53, 'wdbc': 1510, 'kc2': 1063}
WITH_NAN = {'colic': 25, 'hepatitis': 55, 'heart-h': 51, 'credit-approval': 29,
            'cylinder-bands': 6332, 'sick': 38}
_cache = {}


def load_real(name):
    """-> X (float32, NaN kept), y (0/1, 1 = minority class). Categoricals become ordinal codes."""
    if name in _cache:
        return _cache[name]
    import openml
    openml.config.set_root_cache_directory(str(ROOT / 'data' / 'openml'))
    ids = {**COMPLETE, **WITH_NAN}
    d = openml.datasets.get_dataset(ids[name], download_qualities=False, download_features_meta_data=False)
    df, y, cat, _ = d.get_data(target=d.default_target_attribute, dataset_format='dataframe')
    for c, is_cat in zip(df.columns, cat):
        if is_cat or df[c].dtype == object or str(df[c].dtype) == 'category':
            codes = df[c].astype('category').cat.codes.astype(float)
            df[c] = codes.where(codes >= 0, np.nan)
    X = df.to_numpy(dtype=np.float32)
    counts = y.astype(str).value_counts()
    y = (y.astype(str) == counts.index[-1]).to_numpy().astype(int)
    keep = X.shape[1] and np.isfinite(X).any(0)          # drop all-NaN columns
    _cache[name] = (X[:, keep], y)
    return _cache[name]


def real_splits(X, y, seed, n_splits=10, max_train=150, max_test=1000):
    n_train = min(max_train, int(0.6 * len(y)))
    sss = StratifiedShuffleSplit(n_splits, train_size=n_train, test_size=min(max_test, len(y) - n_train),
                                 random_state=seed)
    for tr, te in sss.split(X, y):
        yield tr, te


def select_features(X_tr, y_tr, k=10):
    """Top-k features by mutual information, computed on the TRAIN split only (mean-imputed for scoring)."""
    if X_tr.shape[1] <= k:
        return np.arange(X_tr.shape[1])
    filled = np.where(np.isnan(X_tr), np.nanmean(X_tr, 0, keepdims=True), X_tr)
    mi = mutual_info_classif(np.nan_to_num(filled), y_tr, random_state=0)
    return np.sort(np.argsort(-mi)[:k])


# ---------------------------------------------------------------- knock-out
def knock_out(X, rate, mech, rng):
    """Set a fraction `rate` of cells to NaN per column. mech: 'mcar' random; 'mnar' larger values more likely missing; 'mnar_mid' middle values more likely missing (out-of-family)."""
    if rate <= 0:
        return X.copy()
    n, f = X.shape
    z = (X - np.nanmean(X, 0)) / (np.nanstd(X, 0) + 1e-6)
    if mech == 'mcar':
        score = rng.random((n, f))
    elif mech == 'mnar':
        score = 2 * z + rng.gumbel(size=(n, f))
    elif mech == 'mnar_mid':       # NOT in the M4 training prior: values near the column median go missing
        score = -2 * np.abs(z) + rng.gumbel(size=(n, f))
    else:
        raise ValueError(mech)
    miss = score.argsort(0).argsort(0) >= n * (1 - rate)
    out = X.copy()
    out[miss] = np.nan
    return out


# ---------------------------------------------------------------- reference models
def ref_hgb(X_tr, y_tr, X_te):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(random_state=0).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]


def ref_logreg(X_tr, y_tr, X_te):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = make_pipeline(SimpleImputer(strategy='mean', keep_empty_features=True), StandardScaler(),
                      LogisticRegression(max_iter=1000))
    return p.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
