"""Shared helpers: vendored nanoTabPFN import, model factory, inference wrapper, weight paths."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'vendor' / 'nanoTabPFN'))
from model import NanoTabPFNModel  # noqa: E402

from prior import ZOO, impute_and_indicate  # noqa: E402

WEIGHTS = ROOT / 'weights'
RESULTS = ROOT / 'results'
ARCH = dict(embedding_size=96, num_attention_heads=4, mlp_hidden_size=192, num_layers=3, num_outputs=2)

# model id -> whether its input gets missing-indicator columns
INDICATORS = {'M0_official': False, **{k: v.indicators for k, v in ZOO.items()}}
ALL_MODELS = list(INDICATORS)


def device():
    if os.environ.get('NANO_DEVICE'):
        return os.environ['NANO_DEVICE']
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def make_model():
    return NanoTabPFNModel(**ARCH)


def load_model(model_id, seed=0, dev=None):
    m = make_model()
    m.load_state_dict(torch.load(WEIGHTS / f'{model_id}_s{seed}.pt', map_location='cpu'))
    return m.to(dev or device()).eval()


class ZooClassifier:
    """fit / predict_proba around a NanoTabPFNModel. NaN cells are filled with the train-row mean;
    models trained with indicators also get one 0/1 'was missing' column per feature."""

    def __init__(self, model, dev, indicators=False):
        self.model, self.dev, self.indicators = model.to(dev).eval(), dev, indicators

    def fit(self, X_train, y_train):
        self.X_train = np.asarray(X_train, dtype=np.float32)
        self.y_train = np.asarray(y_train, dtype=np.float32)
        return self

    def predict_proba(self, X_test):
        n = len(self.X_train)
        x = np.concatenate([self.X_train, np.asarray(X_test, dtype=np.float32)])
        with torch.no_grad():
            x = torch.from_numpy(x)[None].to(self.dev)
            x = impute_and_indicate(x, n, self.indicators)
            y = torch.from_numpy(self.y_train)[None].to(self.dev)
            logits = self.model((x, y), train_test_split_index=n)[0]
            return F.softmax(logits, dim=1).cpu().numpy()
