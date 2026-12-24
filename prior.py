"""Batched synthetic prior for nanoTabPFN (random-MLP structural causal models).

Every zoo model uses this same generator; they differ only in the knobs of PriorConfig:
  periodic  -> adds sin / sawtooth / triangle units to the activation pool
  steps     -> adds step / staircase / abs units (axis-aligned, tree-like structure)
  missing   -> knocks out cells (MCAR / MAR / MNAR / label-dependent)
  indicators-> appends one 0/1 "was missing" column per feature (needs missing=True to be useful)

Datasets are generated on CPU (seeded torch.Generator) and moved to the training device by train().
"""
from dataclasses import dataclass, replace

import torch

ACTS = ['tanh', 'relu', 'gelu', 'identity', 'elu',   # control pool
        'sin', 'sawtooth', 'triangle',               # periodic
        'step', 'staircase', 'abs']                  # steps
ACT_ID = {n: i for i, n in enumerate(ACTS)}
CONTROL_POOL = ['tanh', 'relu', 'gelu', 'identity', 'elu']
PERIODIC_POOL = ['sin', 'sawtooth', 'triangle']
STEPS_POOL = ['step', 'staircase', 'abs']


@dataclass(frozen=True)
class PriorConfig:
    name: str = 'control'
    periodic: bool = False
    steps: bool = False
    missing: bool = False
    indicators: bool = False
    rows: int = 192
    min_train: int = 16
    max_train: int = 150
    min_feats: int = 2
    max_feats: int = 10
    widths: tuple = (3, 4, 6, 8, 12)   # latent width D is drawn per batch
    min_layers: int = 1
    max_layers: int = 3

    def pool(self):
        p = list(CONTROL_POOL)
        if self.periodic:
            p += PERIODIC_POOL
        if self.steps:
            p += STEPS_POOL
        return p


ZOO = {
    'M1_control':  PriorConfig('M1_control'),
    'M2_periodic': PriorConfig('M2_periodic', periodic=True),
    'M3_steps':    PriorConfig('M3_steps', steps=True),
    'M4_missing':  PriorConfig('M4_missing', missing=True, indicators=True),
    # ablation: sees missing data in training but gets no indicator columns (mean-imputed only)
    'M4b_missing_noind': PriorConfig('M4b_missing_noind', missing=True, indicators=False),
}


def impute_and_indicate(x, split, indicators):
    """x: (B,R,F) with NaN for missing cells. Fills NaN with the observed mean of the first `split`
    rows (so the model's own train-statistics normalisation maps them to ~0) and optionally appends
    0/1 missing-indicator columns. Used identically in training and at inference."""
    obs = ~torch.isnan(x)
    xt, ot = x[:, :split], obs[:, :split]
    cnt = ot.sum(1, keepdim=True).clamp(min=1)
    mean = torch.where(ot, xt, torch.zeros_like(xt)).sum(1, keepdim=True) / cnt
    filled = torch.where(obs, x, mean.expand_as(x))
    if indicators:
        return torch.cat([filled, (~obs).to(filled.dtype)], dim=-1)
    return filled


class SCMPrior:
    """Iterable of {'x','y','train_test_split_index'} dicts, drop-in for nanoTabPFN's train()."""

    def __init__(self, cfg: PriorConfig, num_steps: int, batch_size: int = 32, seed: int = 0):
        self.cfg, self.num_steps, self.batch_size = cfg, num_steps, batch_size
        self.g = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self.num_steps

    def __iter__(self):
        for _ in range(self.num_steps):
            yield self.sample_batch()

    # ---- random helpers (all use the seeded generator) ----
    def _rand(self, *s):
        return torch.rand(*s, generator=self.g)

    def _randn(self, *s):
        return torch.randn(*s, generator=self.g)

    def _randint(self, lo, hi, *s):
        return torch.randint(lo, hi, s, generator=self.g)

    def _uniform(self, lo, hi, *s):
        return lo + (hi - lo) * self._rand(*s)

    # ---- activations ----
    def _activate(self, h, act_idx, pool):
        B, _, D = h.shape
        omega = self._uniform(1.0, 5.0, B, 1, D)
        phase = self._uniform(0.0, 6.2832, B, 1, D)
        thr = self._randn(B, 1, D) * 0.7
        k = self._uniform(1.0, 3.0, B, 1, D)
        two_pi = 6.2832
        frac = lambda v: v - torch.floor(v)
        fns = {
            'tanh': lambda: torch.tanh(h),
            'relu': lambda: torch.relu(h),
            'gelu': lambda: torch.nn.functional.gelu(h),
            'identity': lambda: h,
            'elu': lambda: torch.nn.functional.elu(h),
            'sin': lambda: torch.sin(omega * h + phase),
            'sawtooth': lambda: 2 * frac(omega * h / two_pi + phase / two_pi) - 1,
            'triangle': lambda: 2 * torch.abs(2 * frac(omega * h / two_pi + phase / two_pi) - 1) - 1,
            'step': lambda: torch.sign(h - thr),
            'staircase': lambda: torch.round(k * h) / k,
            'abs': lambda: torch.abs(h),
        }
        out = torch.zeros_like(h)
        for name in pool:
            out = torch.where(act_idx == ACT_ID[name], fns[name](), out)
        return out

    # ---- missingness ----
    def _missing_mask(self, x, yc):
        """Boolean (B,R,F), True = cell missing. Exactly rate*R cells per column are knocked out."""
        B, R, F = x.shape
        rate = torch.where(self._rand(B) < 0.25, torch.zeros(B), self._uniform(0.05, 0.5, B))
        mech = torch.multinomial(torch.tensor([0.4, 0.25, 0.2, 0.15]), B, replacement=True, generator=self.g)
        z = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)
        partner = (torch.arange(F)[None, :] + self._randint(1, max(F, 2), B, F)) % F
        z_partner = torch.gather(z, 2, partner[:, None, :].expand(B, R, F))
        zy = ((yc - yc.mean(1, keepdim=True)) / (yc.std(1, keepdim=True) + 1e-6))[:, :, None].expand(B, R, F)
        sign = (self._randint(0, 2, B, 1, F) * 2 - 1).float()
        a = self._uniform(1.0, 3.0, B, 1, 1)
        gumbel = -torch.log(-torch.log(self._rand(B, R, F).clamp(1e-6, 1 - 1e-6)))
        m = mech[:, None, None]
        score = torch.where(m == 0, self._rand(B, R, F),
                torch.where(m == 1, a * sign * z_partner + gumbel,
                torch.where(m == 2, a * sign * z + gumbel, a * sign * zy + gumbel)))
        ranks = score.argsort(1).argsort(1)
        return ranks >= (R * (1 - rate))[:, None, None]

    # ---- one batch ----
    def sample_batch(self):
        c, B, R = self.cfg, self.batch_size, self.cfg.rows
        D = c.widths[int(self._randint(0, len(c.widths), 1))]
        F = int(self._randint(c.min_feats, c.max_feats + 1, 1))
        L = int(self._randint(c.min_layers, c.max_layers + 1, 1))
        split = int(self._randint(c.min_train, c.max_train + 1, 1))
        pool = c.pool()
        pool_ids = torch.tensor([ACT_ID[n] for n in pool])

        z = self._randn(B, R, D)
        uni = self._rand(B, 1, 1) < 0.25
        z = torch.where(uni, (self._rand(B, R, D) - 0.5) * 3.4641, z)
        h, nodes = z, [z]          # input latents are observable nodes too
        for _ in range(L):
            sigma = torch.exp(self._uniform(-0.35, 0.5, B))
            keep = self._uniform(0.3, 1.0, B)
            W = self._randn(B, D, D) * (sigma / torch.sqrt(D * keep))[:, None, None]
            W = W * (self._rand(B, D, D) < keep[:, None, None])
            pre = h @ W + self._randn(B, 1, D) * 0.3
            act_idx = pool_ids[self._randint(0, len(pool), B, 1, D)]
            h = self._activate(pre, act_idx, pool)
            h = h + torch.exp(self._uniform(-4.6, -1.2, B))[:, None, None] * self._randn(B, R, D)
            h = (h - h.mean(1, keepdim=True)) / (h.std(1, keepdim=True) + 1e-6)
            nodes.append(h)
        nodes = torch.cat(nodes, -1)
        # target: a node from a computed layer (not an input latent); features: random other nodes
        n_nodes = nodes.shape[-1]
        t_idx = D + self._randint(0, n_nodes - D, B)                 # (B,) index into computed nodes
        yc = torch.gather(nodes, 2, t_idx[:, None, None].expand(B, R, 1)).squeeze(-1)
        score = self._rand(B, n_nodes)
        score.scatter_(1, t_idx[:, None], 2.0)                      # push the target to the end
        perm = score.argsort(1)
        F = min(F, n_nodes - 1)
        x = torch.gather(nodes, 2, perm[:, None, :F].expand(B, R, F))

        q = self._uniform(0.2, 0.8, B)
        thr = yc.sort(1).values.gather(1, (q * (R - 1)).long()[:, None])
        y = (yc > thr).float()

        if c.missing:
            miss = self._missing_mask(x, yc)
            x = impute_and_indicate(x.masked_fill(miss, float('nan')), split, c.indicators)
        return dict(x=x, y=y, train_test_split_index=split)

