"""Train the prior zoo. Same architecture, steps, lr, batch size for every model; only the prior differs.

  python 01_train_zoo.py --models M1_control M2_periodic --seeds 0 1 2 --steps 2000 --parallel 3
Weights -> weights/<id>_s<seed>.pt; per-run wall-clock + learning curve -> results/train/<id>_s<seed>.json
Several runs are launched as separate processes (MPS keeps cached memory per process, so one process
per run is both safer and lets runs share the laptop).
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import schedulefree
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from zoo import ALL_MODELS, INDICATORS, RESULTS, WEIGHTS, ZooClassifier, device, make_model
from prior import ZOO, SCMPrior
from train import PriorDumpDataLoader, train  # vendored nanoTabPFN train.py

Xb, yb = load_breast_cancer(return_X_y=True)
BC = train_test_split(Xb, yb, test_size=0.5, random_state=0)


def bc_auc(model, dev, indicators):
    X_tr, X_te, y_tr, y_te = BC
    clf = ZooClassifier(model, dev, indicators).fit(X_tr, y_tr)
    return float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))


def enable_checkpointing(model):
    """Recompute each transformer block in the backward pass: identical maths, ~35 % less activation memory.
    Needed because macOS leaves a single MPS process only ~5 GiB on an 18 GB laptop."""
    for blk in model.transformer_blocks:
        f = blk.forward
        blk.forward = lambda src, train_test_split_index, f=f: checkpoint(f, src, train_test_split_index, use_reentrant=False)


def train_loop(model, prior, lr, dev, steps_per_eval, eval_func, ckpt_path, ckpt_every=100, max_retries=60):
    """Same maths as vendor/nanoTabPFN train.py (schedule-free AdamW, CE loss on test rows, grad-clip 1.0), plus:
    OOM retry (the shared MPS memory cap fluctuates with other apps), checkpoint + resume every `ckpt_every` steps."""
    model.to(dev)
    opt = schedulefree.AdamWScheduleFree(model.parameters(), lr=lr, weight_decay=0.0)
    crit = nn.CrossEntropyLoss()
    start, train_time, hist = 0, 0.0, []
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt'])
        start, train_time, hist = ck['step'], ck['train_time'], ck['hist']
        print(f'resumed at step {start}', flush=True)
    model.train(); opt.train()
    it = iter(prior)
    for _ in range(start):
        next(it)                                   # deterministic generator: fast-forward
    for step in range(start, prior.num_steps):
        data = next(it)
        t0 = time.time()
        for attempt in range(max_retries):
            try:
                split = data['train_test_split_index']
                x, y = data['x'].to(dev), data['y'].to(dev)
                out = model((x, y[:, :split]), train_test_split_index=split)
                loss = crit(out.reshape(-1, out.shape[-1]), y[:, split:].reshape(-1).long())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step(); opt.zero_grad()
                break
            except RuntimeError as e:
                if 'out of memory' not in str(e):
                    raise
                opt.zero_grad(set_to_none=True)
                if dev == 'mps':
                    torch.mps.empty_cache()
                print(f'step {step}: OOM, retry {attempt + 1}', flush=True)
                time.sleep(10)
        else:
            raise RuntimeError('out of memory after all retries')
        train_time += time.time() - t0
        if step % steps_per_eval == steps_per_eval - 1:
            model.eval(); opt.eval()
            scores = eval_func(model)
            hist.append((train_time, scores))
            print(f'time {train_time:7.1f}s | loss {loss.item():7.4f} | ' +
                  ' | '.join(f'{k} {v:7.4f}' for k, v in scores.items()), flush=True)
            model.train(); opt.train()
        if (step + 1) % ckpt_every == 0 and step + 1 < prior.num_steps:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step + 1,
                            train_time=train_time, hist=hist), ckpt_path)
    model.eval(); opt.eval()
    return model, hist


def run_one(model_id, seed, steps, batch, lr, dump):
    dev = device()
    torch.manual_seed(seed)
    model = make_model()
    if dev == 'mps':
        enable_checkpointing(model)
    if model_id == 'M0_official':
        prior = PriorDumpDataLoader(dump, num_steps=steps, batch_size=batch, device=dev)
    else:
        prior = SCMPrior(ZOO[model_id], steps, batch, seed=seed)
    ind = INDICATORS[model_id]
    t0 = time.time()
    if model_id == 'M0_official':
        eval_func = lambda clf: {'breast_cancer_auc': bc_auc(clf.model, dev, ind)}
        model, hist = train(model, prior, lr=lr, device=dev, steps_per_eval=max(steps // 10, 1), eval_func=eval_func)
    else:
        eval_func = lambda m: {'breast_cancer_auc': bc_auc(m, dev, ind)}
        model, hist = train_loop(model, prior, lr, dev, max(steps // 10, 1), eval_func,
                                 WEIGHTS / 'partial' / f'{model_id}_s{seed}.pt')
    wall = time.time() - t0 if model_id == 'M0_official' else hist[-1][0]
    WEIGHTS.mkdir(exist_ok=True)
    (RESULTS / 'train').mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, WEIGHTS / f'{model_id}_s{seed}.pt')
    row = dict(model=model_id, seed=seed, steps=steps, batch=batch, lr=lr, device=dev,
               wall_seconds=round(wall, 1), breast_cancer_auc=round(hist[-1][1]['breast_cancer_auc'], 4),
               curve=[(round(t, 1), round(s['breast_cancer_auc'], 4)) for t, s in hist])
    (RESULTS / 'train' / f'{model_id}_s{seed}.json').write_text(json.dumps(row))
    print(f"-> {model_id} s{seed}: {row['wall_seconds']} s, breast_cancer AUC {row['breast_cancer_auc']}", flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=ALL_MODELS)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=4e-3)
    ap.add_argument('--dump', default='data/300k_150x5_2.h5')
    ap.add_argument('--parallel', type=int, default=3)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    runs = [(m, s) for m in a.models for s in a.seeds
            if a.force or not (WEIGHTS / f'{m}_s{s}.pt').exists()]
    if len(runs) == 1:
        run_one(*runs[0], a.steps, a.batch, a.lr, a.dump)
    else:
        def launch(r):
            m, s = r
            cmd = [sys.executable, __file__, '--models', m, '--seeds', str(s), '--steps', str(a.steps),
                   '--batch', str(a.batch), '--lr', str(a.lr), '--dump', a.dump, '--force']
            (RESULTS / 'train').mkdir(parents=True, exist_ok=True)
            for attempt in range(4):                       # a crashed run resumes from its checkpoint
                with open(RESULTS / 'train' / f'{m}_s{s}.log', 'a') as log:
                    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
                print(f'{m} s{s}: exit {rc} (attempt {attempt + 1})', flush=True)
                if rc == 0:
                    break
                time.sleep(30)
        with ThreadPoolExecutor(a.parallel) as ex:
            list(ex.map(launch, runs))
