# crystal-rep-bench

**How much do universal machine-learned interatomic potentials actually know about a crystal — and how do we measure it without fooling ourselves?**

Universal MLIPs (MACE-MP-0, CHGNet, Orb) are trained to predict energies and forces, but on the way they learn a general-purpose representation of atomic environments. This repo treats them as *frozen crystal encoders* and asks three questions:

1. **Probing** — which properties can be read out of each representation, how data-efficiently, and do they beat classical descriptors (geometry-only SOAP, Magpie composition features)?
2. **Alignment** — can a structure representation be aligned with natural-language descriptions of the same crystal (CLIP-style contrastive learning), and is that alignment more than formula matching?
3. **Honest evaluation** — how much do random splits, near-duplicates and pretraining overlap inflate the numbers, and do models that look good on Matbench hold up on a real out-of-distribution problem (oxygen-doped Li₆PS₅Cl argyrodite, 500 DFT configurations)?

> 🚧 Work in progress. Results will be added as each module lands.

## Design

```
data/processed/*.jsonl.gz      structures + targets (environment-neutral)
        │
        ├── envs/.venv-mace    ─┐
        ├── envs/.venv-chgnet  ─┼─ scripts/embed.py ──► cache/embeddings/<encoder>-<hash>/<task>/embeddings.npz
        ├── envs/.venv-orb     ─┤
        └── envs/.venv-analysis ┘  (SOAP, Magpie, Robocrystallographer texts, probes, alignment, figures)
```

* **Encoders are decoupled from analysis.** Each MLIP runs in its own environment (their torch/e3nn pins conflict); they communicate only through files on disk.
* **Cache keys are content hashes** of encoder name, parameters and package version — changing anything recomputes, nothing is silently reused.
* **Long jobs are resumable.** Embedding and text generation write chunked part files and skip finished ids on restart; failures are logged, not fatal.

| Encoder | Architecture | Pretraining data | Notes |
|---|---|---|---|
| `mace_mp_small` | equivariant MPNN | MPtrj (Materials Project) | invariant node features, all layers |
| `chgnet` | graph + charge/magmom | MPtrj | + CHGNet's native crystal readout |
| `orb_v3_direct_omat` | non-equivariant GNS | OMat24 (**not** Materials Project) | useful contrast for pretraining overlap |
| `soap_geom` | — | — | single-species SOAP: geometry only |
| `magpie` | — | — | elemental statistics: composition only |

## Setup

```bash
brew install uv
bash envs/setup_envs.sh          # analysis, mace, chgnet, orb  (Python 3.12)

# check every encoder in its own env (prints dim and ms/structure)
envs/.venv-mace/bin/python     scripts/smoke_test.py --encoder mace_mp_small
envs/.venv-chgnet/bin/python   scripts/smoke_test.py --encoder chgnet
envs/.venv-orb/bin/python      scripts/smoke_test.py --encoder orb_v3_direct_omat
envs/.venv-analysis/bin/python scripts/smoke_test.py --encoder soap_geom
envs/.venv-analysis/bin/python scripts/smoke_test.py --encoder magpie
envs/.venv-analysis/bin/python -m pytest -q
```

## Pipeline

```bash
export PYTHONUNBUFFERED=1   # progress shows live even through `| tee`
A=envs/.venv-analysis/bin/python
$A scripts/prepare_data.py                                   # Matbench -> data/processed
$A scripts/generate_texts.py --tasks mp_gap --workers 8      # Robocrystallographer (resumable)
envs/.venv-mace/bin/python   scripts/embed.py --encoder mace_mp_small     --tasks all
envs/.venv-chgnet/bin/python scripts/embed.py --encoder chgnet            --tasks all
envs/.venv-orb/bin/python    scripts/embed.py --encoder orb_v3_direct_omat --tasks all
$A scripts/embed.py --encoder soap_geom --tasks all
$A scripts/embed.py --encoder magpie    --tasks all
```

### Module 2 — probes

```bash
$A scripts/run_probes.py --skip-mlp     # ridge on all splits + learning curves (minutes)
$A scripts/run_probes.py                # adds the MLP probe on the random split
$A scripts/summarize_probes.py          # skill, split penalties, ranking robustness, MAE with CI
$A scripts/compare_reps.py              # paired-bootstrap: is the best representation really better?
$A scripts/inspect_targets.py           # target distributions; where the error mass sits
```

Every representation is scored with 5-fold CV and out-of-fold MAE with a 95% bootstrap CI,
alongside a predict-the-median baseline. Ridge (tuning-free) is the primary probe; a small MLP
with fixed hyperparameters is a complementary check for non-linearly encoded information.

Lessons from building the harness, all now encoded in it (each has a unit test):

* **Clip standardised features.** Under leave-cluster-out splits, a descriptor dimension that is
  almost constant in the training fold can be thousands of standard deviations away in the test
  cluster; a linear probe then extrapolates without bound (we saw Magpie errors 100x worse than
  the mean predictor). Standardised features are clipped to ±10σ. A unit test reproduces the
  failure (predictions of ~5·10⁴ without the clip, ~2 with it).
* **Fit heavy-tailed targets in log space.** The dielectric target has skewness 15 (median 2.1,
  max 62); the top 5% of targets carry a third of the total error for every representation.
  Tasks with positive targets and skewness > 3 are fit on log(y); errors are reported in y units.
  This changed a conclusion: before the fix, MACE appeared to beat Orb on the dielectric task;
  after it, Orb is better by ~7% (paired bootstrap, CI excludes zero). The earlier "result" was
  the heavy tail talking.
* **Bound back-transformed predictions.** With a log target, an MLP on a 636-sample task can
  predict far outside the training range in log space, and exp() amplifies it into errors of
  thousands of meV/atom. Log-space predictions are clipped to the training range.

### Evaluating the evaluation

Split strategies, from easiest to hardest:

| Split | Held out together | Question |
|---|---|---|
| `random` | nothing | the number most papers report |
| `chemsys` | same chemical system (e.g. Li-P-S) | chemical extrapolation |
| `cluster_classical` | k-means clusters in SOAP+Magpie space | unseen kinds of materials |
| `cluster_orb` | clusters in Orb-embedding space | same, different notion of "kind" |
| `cluster_mace` | clusters in MACE-embedding space | same, different notion of "kind" |

A leave-cluster-out split pushes test points away from training points *in the space it was
built in*, which handicaps representations close to that space. A single cluster split
therefore quietly favours some representations over others. We build it in three spaces and
report whether conclusions survive the choice (`summarize_probes.py`, ranking table).

### Module 1 — structure ↔ text alignment

```bash
$A scripts/embed_texts.py                 # MatSciBERT embeddings of 3 text variants (~15-20 min, MPS)
$A scripts/train_align.py                 # 4 structure reps x 3 text variants x 2 splits x 3 seeds
$A scripts/summarize_align.py             # Recall@1 table + how much survives masking
$A scripts/query_demo.py "layered structure with edge-sharing octahedra"
```

A CLIP-style model aligns frozen structure embeddings with frozen MatSciBERT embeddings of
Robocrystallographer descriptions; only two small projection heads and a temperature are
trained (symmetric InfoNCE, early stopping on validation loss). The point is not the retrieval
score itself but **what the alignment relies on**. Descriptions contain the chemical formula and
often a prototype name ("Molybdenite structured"), both of which allow alignment without any
structural understanding. Three text variants separate these:

| Variant | Example |
|---|---|
| `full` | *Sr2Mg1 is Molybdenite structured and crystallizes in the hexagonal P6_3/mmc space group…* |
| `masked` | *[FORMULA] is Molybdenite structured … [ELEMENT] is bonded to three equivalent [ELEMENT] atoms…* |
| `masked_proto` | *[FORMULA] is [PROTOTYPE] structured …* |
| `masked_proto_num` | *… All [ELEMENT]-[ELEMENT] bond lengths are [NUM] Å.* (only topology and coordination left) |

Magpie (composition only) and geometry-only SOAP bracket the two shortcuts. Retrieval is
measured on fixed pools of 1,000 held-out structures (chance Recall@1 = 0.1%), averaged over
5 pools and 3 seeds, on a random and a leave-cluster-out split.

## Tasks

| Task | N | Target | Kind |
|---|---|---|---|
| `jdft2d` | 636 | exfoliation energy | energetic |
| `phonons` | 1,265 | last phonon DOS peak | vibrational |
| `dielectric` | 4,764 | refractive index | electronic |
| `log_gvrh` | 10,987 | log shear modulus | mechanical |
| `mp_gap` | 20,000 (random subset) | PBE band gap | electronic |

Structures with more than 200 atoms are dropped to keep everything laptop-sized; counts are logged in `data/processed/prep_stats.json`. Numbers here are therefore **not** comparable to the official Matbench leaderboard, and are not meant to be.

## Status

- [x] Module 0 — data, encoders, cache, resumable jobs, tests, CI
- [x] Module 2 — probes, learning curves, bootstrap CIs (code; results pending)
- [x] Module 3a — random / chemical-system / cluster splits in three descriptor spaces; paired bootstrap
- [ ] Module 3b — argyrodite OOD case study
- [x] Module 1 — structure ↔ text contrastive alignment, formula/prototype-masking ablations (code; results pending)

## License

MIT
