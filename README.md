# The Prior Forge

**Same dots, different imaginations.** A tiny TabPFN can only recognise the kinds of structure its
synthetic training data contained. I trained a small zoo of [nanoTabPFN](https://github.com/automl/nanoTabPFN)
models that differ from a control model in exactly one ingredient of that synthetic data, then measured
what each ingredient buys and what it costs. There is also a browser playground where you draw dots and
watch all four models react.

> Door 22 entry, Advent of TabPFN 4. Everything here runs on a laptop; no API keys are needed anywhere.

**Playground: https://studistudident.github.io/tabpfn-door22-prior-forge/** (source in `docs/`). Hand-written JS forward
pass, ~1.4 MB of weights per model, no build step.

## The idea in one paragraph

nanoTabPFN has 0.35M parameters and is pre-trained on synthetic tables. It never sees your data during
training, only during inference, as context. So whatever it can do with your data must already have
been in its prior. If that is true, changing the prior should change what the model can do in a
predictable way. That is the hypothesis, per model:

| Model | Change vs. control (M1) | What I expect |
|---|---|---|
| M1 control | smooth random networks (tanh, relu, gelu, identity, elu) | the reference |
| M2 +periodic | adds sin / sawtooth / triangle units | better on stripes and ring-like structure |
| M3 +steps | adds step / staircase / abs units | better on XOR and other axis-aligned, tree-like structure |
| M4 +missing | tables have empty cells (MCAR, MAR, MNAR, label-dependent); the classifier wrapper fills them with the train mean and appends 0/1 "was missing" columns | better when values are missing for a reason; may cost a little on complete data |
| M4b (ablation) | same as M4 but without the indicator columns | how much of M4's effect is the indicators |
| M0 official | the course baseline, trained on the official prior dump | reference only; it uses a different generator |

The model code is untouched. Only the data the model is trained on changes (plus a small wrapper for M4).

## What I found

Short version: the knobs do what they say, the effects are real but modest, and the biggest one only
shows up under one kind of missing data. Details below.

1. **Missing-data prior (M4) is the clear win, but a specific one.** When larger values are more likely
   to be missing (MNAR), M4 at 50 % missing cells reaches AUC 0.811 versus 0.687 for the control
   (paired difference +0.123 ± 0.025). HistGradientBoosting gets 0.798. When cells go missing
   completely at random, M4 gains nothing and pays about 0.005 AUC on complete data.
2. **Most of that gain comes from training on missing data, not from the indicator columns.** The
   ablation without indicators (M4b) recovers +0.104 of the +0.123.
3. **It does not generalise beyond the mechanisms it saw.** For "middle values go missing", a mechanism
   that is in no training prior, M4 is slightly worse than the control (−0.006 at 50 %). I added that
   test because my main MNAR test belongs to the same family as the M4 training prior, so that gain
   alone proves less than it looks.
4. **Periodic units help on stripes and rings, steps help on XOR, as predicted, but by small margins.**
   M2 vs M1: stripes +0.033, circles +0.114. M3 vs M1: XOR +0.035. Checkerboard stays near chance for
   every model at 40–80 points.
5. **On real small datasets, almost nothing separates M1–M4b** when the tables are complete
   (mean AUC 0.857–0.861). M4's +0.015 on the datasets with natural NaNs comes entirely from
   `cylinder-bands`; without it the means are 0.891 vs 0.892.
6. **The official M0 beats my whole zoo on the 2D toy tasks** (circles 0.98 vs 0.80, XOR 0.96 vs 0.88).
   Its prior is richer than my control. My single knobs are small steps toward a richer prior, not a
   replacement for one.

## Results

All numbers are AUC unless stated. Models are trained with 3 seeds each. "±" over seeds is a std; the
paired confidence intervals treat draws or dataset-splits as the unit and **do not include
training-seed variance**, which is only 3 samples.

### Toy 2D tasks (N = 40 and 80 context points, 20 random draws each)

Mean AUC (see `results/toy_table.csv`, figure `results/fig_toy_heatmap.png`):

| task | M0 official | M1 control | M2 +periodic | M3 +steps | M4 +missing | M4b | HGB | LogReg |
|---|---|---|---|---|---|---|---|---|
| moons | 0.977 | 0.961 | 0.962 | 0.958 | 0.967 | 0.967 | 0.900 | 0.954 |
| circles | 0.983 | 0.801 | **0.915** | 0.830 | 0.780 | 0.846 | 0.673 | 0.489 |
| xor | 0.956 | 0.883 | 0.895 | **0.917** | 0.790 | 0.816 | 0.726 | 0.498 |
| checkerboard | 0.561 | 0.526 | 0.535 | 0.532 | 0.510 | 0.515 | 0.536 | 0.499 |
| stripes | 0.671 | 0.625 | **0.658** | 0.619 | 0.636 | 0.635 | 0.716 | 0.635 |
| spiral | 0.772 | 0.715 | 0.725 | 0.717 | 0.707 | 0.705 | 0.666 | 0.715 |

Paired difference vs. M1 (± 95 % CI over draws):

| task | M2 | M3 | M4 |
|---|---|---|---|
| circles | +0.114 ± 0.017 | +0.029 ± 0.015 | −0.021 ± 0.013 |
| xor | +0.013 ± 0.008 | +0.035 ± 0.011 | **−0.093 ± 0.018** |
| stripes | +0.033 ± 0.006 | −0.007 ± 0.004 | +0.010 ± 0.004 |
| checkerboard | +0.008 ± 0.004 | +0.006 ± 0.004 | −0.016 ± 0.005 |

The M4 cost on XOR is real and large. A model that spent its capacity learning to cope with empty
cells is worse at a clean 2D pattern. The decision maps (`results/fig_decision_maps.png`) show it.

### Real small binary datasets (OpenML, train ≤ 150 rows, test ≤ 1000, ≤ 10 features, 10 splits)

Full table with per-dataset numbers: `results/real_table.md`.

| | M0 | M1 | M2 | M3 | M4 | M4b | HGB | LogReg |
|---|---|---|---|---|---|---|---|---|
| mean, 7 complete datasets | 0.852 | 0.861 | 0.860 | 0.861 | 0.857 | 0.859 | 0.831 | 0.858 |
| mean, 6 datasets with natural NaN | 0.860 | 0.845 | 0.849 | 0.853 | 0.859 | 0.857 | 0.851 | 0.838 |

`cylinder-bands` is the only dataset where M4 clearly wins (0.700 vs 0.608 for M1; HGB 0.748).
Without it the NaN-dataset means for M1 and M4 are 0.892 and 0.891.

### Missing-rate sweep (6 complete datasets, cells knocked out in train and test)

![sweep](results/fig_missing_sweep.png)

Paired difference to M1 (mean ± 95 % CI over 30 dataset-splits):

| mechanism | at 0 % | at 30 % | at 50 % |
|---|---|---|---|
| MCAR (random) | M4 −0.005 ± 0.004 | −0.007 ± 0.004 | −0.002 ± 0.004 |
| MNAR (large values missing, same family as M4 prior) | −0.005 ± 0.004 | +0.059 ± 0.013 | **+0.123 ± 0.025** |
| middle values missing (not in any prior) | −0.005 ± 0.004 | −0.012 ± 0.005 | −0.006 ± 0.005 |

M2 and M3 also gain a little under MNAR at 50 % (+0.030 and +0.019). I have no explanation I would bet on.

### Did the prior generator itself work?

On breast-cancer (a sanity check inside the training loop) every zoo model lands at AUC 0.986–0.995,
the same level as the official M0 (0.984–0.991). So the zoo is not handicapped by my generator being
broken. It is weaker than M0 on structured 2D tasks, see finding 6.

## How the zoo is built

`prior.py` is a batched torch generator of structural causal models: a random network of 1–3 layers with
latent width drawn from {3, 4, 6, 8, 12}, sparse random weights, intrinsic noise, standardised layer
outputs. The target is a random node of a computed layer thresholded at a random quantile; features are
other random nodes (the input latents count as observable). 2–10 features, 192 rows, train split
uniform in [16, 150]. Each zoo model changes one thing, via `PriorConfig`:

- `periodic`: adds sin / sawtooth / triangle to the activation pool.
- `steps`: adds step / staircase / abs.
- `missing`: knocks out an exact fraction of cells per column (0 for 25 % of datasets, otherwise 5–50 %),
  mechanism drawn from MCAR 40 %, MAR 25 %, MNAR-self 20 %, label-dependent 15 %.
  `indicators=True` appends one 0/1 column per feature.

Training follows the nanoTabPFN recipe (schedule-free AdamW, cross-entropy on the test rows, gradient
clipping 1.0, batch 32, 2000 steps) with two differences: the zoo uses lr 2e-3 (M0 keeps the official
4e-3) and my own training loop that adds checkpoint/resume. Same architecture everywhere:
embedding 96, 4 heads, 3 layers, 0.35M parameters.

### What went wrong on the way (and what I changed)

- **My first prior had almost no signal.** The target was a random node of a 24-wide, 2–4 layer
  network, features were other random nodes, and HistGradientBoosting reached only 0.60 AUC on such
  datasets. The model's loss stayed at ln 2 = 0.693. After switching to narrow, shallow networks with
  observable input latents, HGB reaches 0.81 and training works. All zoo models were retrained after
  this fix; none of the earlier runs is used anywhere.
- **lr 4e-3 collapsed for one seed.** M1 with seed 0 stayed at chance at lr 4e-3 while seed 1 trained
  fine. At 2e-3 and 1e-3 seed 0 trained normally. I used 2e-3 for the whole zoo. M0 is the official
  recipe at 4e-3, so M0 and the zoo do not share an lr.
- **MPS ran out of memory repeatedly** on an 18 GB laptop shared with other apps, so all zoo models
  were trained on the CPU.

## Runtimes

Apple M3 Pro, 18 GB, no GPU used for the zoo.

| | per model |
|---|---|
| M0 official (MPS, 2000 steps) | ≈ 6 min for two runs, 17 min for one that ran while the machine was busy (mean 9.4) |
| M1 / M2 / M3 / M4b (CPU, 3 runs in parallel) | ≈ 29–31 min each |
| M4 (CPU, 3 runs in parallel) | ≈ 90 min each: the indicator columns double the feature width |
| Evaluation of everything | ≈ 8 min |

A single run on its own CPU should be faster than these parallel numbers; I did not time that.
Parallel runs share the machine, so these are wall-clock numbers under load.

## Limitations

- The missing-value knock-out is applied to the whole table (train and test rows together, with the
  per-column rank threshold and z-scores computed over all rows). It models how values go missing in the
  world, not something a model learns from. Models only ever see the masked table.

- Real-data tables are tiny (≤ 150 train rows, ≤ 10 features, top-10 by mutual information on the
  training split). Categorical columns are ordinal-encoded, which is a crude choice.
- Only 3 training seeds per model. The confidence intervals above do not cover seed variance.
- The M4 gain was measured on a missingness mechanism of the same family as its training prior. The
  out-of-family test shows no gain.
- Toy tasks are 2D; the zoo was trained on 2–10 features.
- M5 (heavy-tailed noise / outliers) was planned and not built.
- Binary classification only (nanoTabPFN limitation).

## Reproduce

```bash
./00_setup.sh                       # venv, deps, clones nanoTabPFN at a pinned commit, downloads the prior dump (1 GB)
                                    # (SKIP_DUMP=1 ./00_setup.sh skips the dump; enough to evaluate with the committed weights)
source .venv/bin/activate
python 01_train_zoo.py --models M0_official                          # official baseline, vendored train()
NANO_DEVICE=cpu OMP_NUM_THREADS=3 python 01_train_zoo.py \
    --models M1_control M2_periodic M3_steps M4_missing M4b_missing_noind \
    --seeds 0 1 2 --lr 0.002 --parallel 3                            # the zoo (about 2.5 h on an M3 Pro)
python 02_evaluate.py --suites toy real sweep                        # results/*.csv
python 03_plots.py                                                   # figures and tables
python 04_export_web.py --models M0_official M1_control M2_periodic M3_steps M4_missing --seed 0
node docs/test/parity.test.mjs                                       # JS port vs PyTorch, max |Δlogit| ≈ 1e-6
python -m http.server --directory docs 8000                          # playground
```

Trained weights (`weights/*.pt`, 18 files, 1.4 MB each) are committed, so you can skip training and
run evaluation directly. For a Colab run, use a CPU runtime and train one model at a time.

## Files

| | |
|---|---|
| `prior.py` | the synthetic-data generator and the zoo configs |
| `zoo.py` | model loading and the classifier wrapper (NaN fill + indicators) |
| `01_train_zoo.py` | training, with OOM retry and checkpoint/resume |
| `tasks.py`, `02_evaluate.py` | toy tasks, OpenML loaders, missing-value knock-out, evaluation |
| `03_plots.py` | figures and tables in `results/` |
| `04_export_web.py`, `docs/` | weights export and the playground (`nano.js` is the JS forward pass) |

## Credits

nanoTabPFN by the AutoML group Freiburg ([automl/nanoTabPFN](https://github.com/automl/nanoTabPFN)),
TabPFN by Prior Labs. Datasets from OpenML.
