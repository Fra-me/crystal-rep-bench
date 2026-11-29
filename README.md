# crystal-rep-bench

**What do universal interatomic potentials actually know about crystals, and when can you trust them?**

A benchmark of three universal machine-learned interatomic potentials (MACE-MP-0, CHGNet, Orb v3) used in the three ways materials foundation models are used in practice:

* as **frozen encoders** for property prediction,
* as **structure encoders aligned with text**,
* as **potentials** that replace DFT, tested on 453 DFT configurations from my MSc thesis.

## Why this matters

Pretrained atomistic models are increasingly reused far beyond what they were trained for. Their embeddings feed property predictors, they are being connected to language models, and they stand in for DFT in screening. Each of these uses assumes something about what the model has learned.

This repo tests those assumptions directly. The evaluation is built to catch the usual ways benchmarks flatter models: leaky splits, heavy-tailed targets, and shortcuts in text.

## At a glance

| Question | Answer |
|---|---|
| Which MLIP learns the most transferable representation? | **Orb v3.** First under all five split strategies; beats MACE-MP-0 on all five tasks by 7–33% (paired bootstrap). |
| Do MLIP embeddings beat hand-crafted descriptors? | **Only Orb does, on average.** SOAP + Magpie beats MACE-MP-0 and CHGNet, and beats *every* MLIP on phonons by 34%. |
| Do the embeddings encode structure, or mostly chemistry? | **Mostly chemistry.** Mask element names out of text descriptions and MLIP retrieval drops by 57–67%; a geometry-only descriptor drops by 12%. |
| Can they replace DFT on a system they have never seen? | **For screening, yes; for ground states, no.** 94–99% of oxygen site preferences right, but the exact ground state only 31–62% of the time. |
| Is the best encoder also the best potential? | **No.** Orb, the best encoder, gets trapped in relaxations on the thesis system; a cross-model diagnosis shows why. |
| How much does evaluation design matter? | **A lot.** Random splits are 9–27% optimistic; one target transform *reversed* a model ranking. |

![](results/figures/fig1_probe_skill_by_split.png)

*Each line is one representation, each column one way of building the test set, from random to leave-cluster-out. The ranking holds under every split; everything gets worse when the test materials are genuinely new.*

**Scope.** About 38k structures from five Matbench tasks, seven representations, five split strategies, a CLIP-style structure–text model with four levels of text masking, and about 1,350 MLIP relaxations of 104-atom cells. Everything runs on a laptop (MacBook Air M4, 16 GB, CPU/MPS). Every number has a 95% confidence interval or a seed spread. Every pipeline step is resumable and unit-tested, with CI on GitHub Actions.

## Findings in more detail

**1. Orb v3 learns the most informative crystal representation, and the ranking is robust.** With a linear probe, Orb is first on average under all five split strategies. It beats MACE-MP-0 on all five tasks by 7–33% (paired bootstrap, every CI excludes zero). Orb was trained on OMat24, *not* on Materials Project, yet wins on Materials Project-derived benchmarks. This suggests that pretraining-data diversity matters more than overlap with the test distribution, although architecture and model size also differ between the models.

**2. Classical descriptors are a hard baseline.** SOAP (geometry) + Magpie (composition) with a linear probe beats MACE-MP-0 and CHGNet on average under every split, and beats *every* MLIP on the phonon task by 34%. Only Orb clears it overall.

**3. MLIP embeddings are chemistry-dominated.** We align structures with text descriptions, then progressively mask chemistry out of the text. This shows which representations carry *structural* information. When formulas and elements are masked, the share of the retrieval score each representation keeps is:

* geometry-only SOAP: 88%
* Orb: 43%
* MACE: 33%
* composition-only Magpie: 28%

MACE behaves closest to a composition descriptor. This agrees with finding 2, from an independent experiment.

**4. On a real out-of-distribution system, universal MLIPs get the physics but not the details.** On 453 DFT configurations of O-doped Li₆PS₅Cl from my thesis, MACE-MP-0 and CHGNet reproduce two features of the DFT reference: oxygen's 16e site preference (94–99% of configuration pairs ordered like DFT) and the deep x = 0.8 hull minimum. But they find the exact ground state of a composition only 31–62% of the time. Orb's relaxations get trapped on this system; a cross-model diagnosis shows why.

**5. The evaluation design changes the answer.** Random splits are optimistic by 9–27% relative to leave-cluster-out splits, while grouping by chemical system barely matters (~2%). A heavy-tailed target (dielectric, skewness 15) *reversed* a model comparison until it was fit in log space. Leave-cluster-out splits also penalize representations close to the space the clusters are built in, so we build them in three spaces. Each of these is a unit-tested part of the harness ("Lessons" below).

## Module 1: probing frozen representations

Five Matbench tasks, ~38k structures. Each representation is a frozen embedding (per-atom features, mean (+ std) pooled); a **ridge** probe (tuning-free, primary) and a small **MLP** (fixed hyperparameters, complementary) are trained on top with 5-fold CV. Out-of-fold MAE is reported with a 95% bootstrap CI against a predict-the-median baseline.

| Task | N | Target | Kind |
|---|---|---|---|
| `jdft2d` | 636 | exfoliation energy | energetic |
| `phonons` | 1,265 | last phonon DOS peak | vibrational |
| `dielectric` | 4,763 | refractive index | electronic |
| `log_gvrh` | 10,987 | log shear modulus | mechanical |
| `mp_gap` | 20,000 (random subset) | PBE band gap | electronic |

**Skill = 1 − MAE / MAE(median predictor)**, ridge probe, mean over the five tasks:

| Representation | random | chem. system | cluster (SOAP+Magpie) | cluster (Orb) | cluster (MACE) |
|---|---|---|---|---|---|
| Orb v3 [mean+std] | **0.585** | **0.572** | **0.516** | **0.495** | **0.537** |
| SOAP + Magpie | 0.518 | 0.507 | 0.433 | 0.433 | 0.464 |
| MACE-MP-0 [mean+std] | 0.486 | 0.470 | 0.411 | 0.391 | 0.390 |
| CHGNet [mean+std] | 0.436 | 0.427 | 0.372 | 0.342 | 0.356 |
| SOAP (geometry only) | 0.376 | 0.366 | 0.270 | 0.272 | 0.305 |
| Magpie (composition only) | 0.347 | 0.345 | 0.270 | 0.230 | 0.294 |
| CHGNet [native readout] | 0.265 | 0.259 | 0.217 | 0.209 | 0.227 |

Further observations:

* **Non-linear readout matters for electronic properties.** The MLP halves the band-gap error for every MLIP (Orb 0.47 → 0.23 eV), and Orb stays best. The information is there but not linearly encoded.
* **CHGNet's own crystal readout** is the worst representation linearly but recovers with the MLP (log G: 0.190 → 0.108). The last layer specializes towards energy without discarding information.
* **An untuned MLP is not a reliable probe below ~5k samples:** on `jdft2d` and `dielectric` it is worse than ridge for every MLIP. We report it only as a complement.

![](results/figures/fig2_learning_curves.png)

## Module 2: structure ↔ text alignment

A CLIP-style model aligns frozen structure embeddings with frozen [MatSciBERT](https://huggingface.co/m3rg-iitd/matscibert) embeddings of [Robocrystallographer](https://github.com/hackingmaterials/robocrystallographer) descriptions (10k structures). Only two small projection heads and a temperature are trained (symmetric InfoNCE, early stopping on validation loss). Retrieval is evaluated on fixed pools of 1,000 held-out structures (chance Recall@1 = 0.001), averaged over 5 pools and 3 seeds, under a random and a leave-cluster-out split.

The point is not the retrieval score itself but **what the alignment relies on**. Four text variants remove information step by step:

| Variant | What the text still contains |
|---|---|
| `full` | *Sr2Mg1 is Molybdenite structured and crystallizes in the hexagonal P6_3/mmc space group…* |
| `masked` | formulas and element names → `[FORMULA]`, `[ELEMENT]` |
| `masked_proto` | + prototype name → `[PROTOTYPE]` |
| `masked_proto_num` | + bond lengths and angles → `[NUM]`: only topology and coordination left |

Text → structure Recall@1 (mean of 3 seeds):

| Representation | full | − chemistry | − prototype | − distances | **cluster split, − distances** |
|---|---|---|---|---|---|
| MACE-MP-0 | **0.912** | 0.301 | 0.306 | 0.229 | 0.079 |
| Magpie (composition only) | 0.876 | 0.243 | 0.235 | 0.175 | 0.061 |
| Orb v3 | 0.811 | 0.353 | 0.345 | 0.275 | **0.106** |
| SOAP (geometry only) | 0.488 | **0.431** | **0.405** | **0.276** | 0.091 |

* **With full text, alignment measures chemistry recognition:** composition-only Magpie nearly matches MACE.
* **Masking chemistry reverses the ranking.** Once formulas and elements are gone, geometry-only SOAP leads on random splits. On the hardest setting (topology-only text, unseen material clusters), Orb is highest, within noise of SOAP.
* **Prototype names are not a shortcut:** the information is redundant with space group and coordination.
* **Structure and chemistry cannot be fully separated.** Masking bond lengths removes about a quarter of the remaining composition signal, but Magpie stays 175× above chance on topology-only text: in real materials, coordination preferences and stoichiometry are themselves chemical. We quantify the leak rather than claim it is gone.

![](results/figures/fig3_alignment_masking.png)

```bash
$A scripts/query_demo.py "[ELEMENT] is bonded to four equivalent [ELEMENT] atoms to form corner-sharing tetrahedra"
```
The demo searches held-out structures only. Free-text queries work less well than queries in the training text's (templated) style, an honest limitation of synthetic descriptions.

## Module 3: MLIPs as potentials on O-doped Li₆PS₅Cl

453 DFT configurations of Li₆PS₅₍₁₋ₓ₎O₅ₓCl, where x is the fraction of S replaced by O (x = 1 is the all-oxide end member Li₆PO₅Cl; 2×1×1 supercell, 104 atoms) from my MSc thesis: 3 levels of S/Cl anti-site disorder × up to 13 oxygen contents × oxygen distributions over the 16e/4d/4a Wyckoff sites × geometrically distinct configurations. The DFT reference finds oxygen strongly preferring 16e and a convex hull whose only stable doped composition is x = 0.8, plus x = 0.025–0.05 at 12.5% and 37.5% disorder.

**Protocol.** Each MLIP relaxes positions *and* cell (as DFT ISIF=3) from the same initial structure. Formation energies use each model's *own* relaxed end members, so only relative energies are compared. Metrics: hull agreement, site-preference pairwise accuracy, within-composition ranking (Spearman, top-1), formation-energy MAE, plus a zero-shot variant from unrelaxed single points.

**Choosing the optimizer was itself a measurement.** FIRE at fmax 0.05 eV/Å stopped ~30 meV/f.u. above the minimum reached at 0.02, and at 0.02 it stalled within 400 steps on 2 of 3 test structures (one 59 meV/f.u. above the LBFGS minimum). LBFGS at 0.02 converged on all three in ~300 steps; between converged runs the energies agree to ~3 meV/f.u. Protocol: **LBFGS, fmax 0.02 eV/Å, ≤ 500 steps**, stricter than the DFT reference (VASP default EDIFFG, 10⁻³ eV energy criterion).

**Reference DFT is not the models' training DFT.** PBE, 520 eV, but PAW `Li` (Materials Project uses `Li_sv`), `PREC = Med`, and a 2×3×3 k-mesh. Most relaxations were not restarted after their large volume change (up to −46% towards the oxide end member), so high-x DFT energies carry some basis-set uncertainty. Composition-linear offsets (including CHGNet's MP2020-style corrections) cancel in formation energies; the rest sets a floor on achievable agreement.

### Results

MACE-MP-0 and CHGNet, relaxed. Structures that had not converged in 500 steps were rerun with up to 3,000; after that, 3 of 447 doped MACE relaxations and none of CHGNet's remain unconverged and are excluded:

| | MACE-MP-0 | CHGNet |
|---|---|---|
| site preference: pairs of configurations ordered like DFT | **96–99%** | **94%** |
| within-composition ranking, Spearman ρ | 0.70–0.89 | 0.74–0.86 |
| DFT ground state of each composition found (top-1) | 31–39% | 31–62% |
| overall ρ with DFT formation energies | 0.88–0.94 | 0.88–0.93 |
| formation-energy MAE (meV/f.u.) | 170–195 | 90–115 |
| deep hull minimum at x = 0.8 found | ✓ all 3 disorder levels | ✓ all 3 (exact hull at 62.5%) |
| shallow hull points at x = 0.025–0.05 | partly | ✗ |

Ranges are over the three disorder levels. Including the slowly converging structures raised MACE's MAE (from 150–170 when they were excluded): the hardest relaxations are also the least accurate.

* **Universal MLIPs reproduce the qualitative physics out of the box:** oxygen prefers 16e, x = 0.8 is the deep minimum, and good configurations are separated from bad ones.
* **They are screening tools, not arbiters.** The lowest-energy configurations of a composition lie within a few tens of meV/f.u. of each other, below the models' error, so the exact DFT ground state is found only one time in three to two in three.
* **Relaxation is essential.** Single points on the unrelaxed structures give 75–90% site-preference accuracy and ρ 0.48–0.70; relaxing raises them to 94–99% and 0.70–0.89.
* **Errors are mostly configuration-level scatter, not a smooth composition bias.** Fitting a mixing-energy bowing term b·x(1−x) changes CHGNet's MAE by ≤ 2 meV/f.u. and MACE's by at most 18% (at 62.5% disorder); the over-stabilization of x = 0.8 (about −830 vs −440 meV/f.u. at 12.5% disorder) is localized at that composition.

**Orb v3 (conservative) relaxations are not reliable here, and the diagnosis is part of the result.** Unrelaxed single points are as good as the other models (MAE 78–123 meV/f.u. on low-energy configurations), but 15% of relaxations do not converge and some "converged" ones stop far from a minimum. Re-relaxing the worst outliers with saved geometries and cross-evaluating them with both models showed:

* not a neighbour-list truncation (raising Orb's 120-neighbour cap to 400 changes nothing),
* not atomic collapse (shortest distances 1.46–1.59 Å, P–O bond lengths),
* not a spurious minimum: where both models converge, each finds the other's geometry within 1–13 meV/atom,
* but **trapped relaxations:** by Orb's *own* energy, the geometry MACE reached from the same start lies 150–305 meV/atom below where Orb's relaxation stopped.

> The thesis DFT data are not public yet; this module's data, per-configuration results and figures stay git-ignored until cleared for release.

## Lessons from building the harness

Each is encoded in the code and covered by a unit test.

* **Clip standardized features.** Under leave-cluster-out splits, a descriptor dimension that is nearly constant in the training fold can be thousands of σ away in the test cluster. A linear probe then extrapolates without bound (Magpie errors 100× worse than the mean predictor). Features are clipped to ±10σ. The test reproduces the failure: predictions of ~5·10⁴ without the clip, ~2 with it.
* **Fit heavy-tailed targets in log space.** The dielectric target has skewness 15; the top 5% of targets carry a third of the error. Before the fix MACE appeared to beat Orb on this task; after it Orb is better by 7% (CI excludes zero). The earlier "result" was the tail talking.
* **Bound back-transformed predictions.** On a 636-sample task an MLP occasionally predicts far outside the training range in log space, and exp() turns that into errors of thousands of meV/atom. Log-space predictions are clipped to the training range.
* **A cluster split is defined in some space, and that space is not neutral.** Orb, MACE and SOAP+Magpie are each penalized most when clusters are built in their own space (Orb +27% in Orb space, MACE +24% in MACE space, SOAP+Magpie +24% in its own). We report three spaces; the top of the ranking does not move.
* **Paired comparisons, not overlapping CIs.** "Is A better than B" is answered with a paired bootstrap on the same samples (`compare_reps.py`).

## What I would do next with more compute

* **Unfreeze the encoder.** Fine-tune the structure encoder (full or LoRA) inside the alignment objective, and test whether the gained retrieval survives chemistry masking or is more chemistry.
* **Probe during pretraining.** Probe intermediate layers and training checkpoints to see when, and in which layer, each property becomes linearly decodable.
* **Scale the encoders.** Run larger MACE and Orb variants with distributed embedding extraction. The caches are already chunked and content-addressed, so only the compute layer changes.
* **Close the ground-state gap.** Fine-tune on a few hundred LPSCO configurations and measure how many DFT points it takes to find the right ground state.

## Limitations

* Small scale by design: frozen encoders, ridge/MLP probes and projection heads, no distributed training. The pipeline is built to scale (resumable chunked caches, encoders decoupled from analysis, content-hashed cache keys), but has only run on one laptop.
* Text descriptions are templated (Robocrystallographer), not literature; 34–41% are truncated at 512 tokens (the summary sentences come first and are always kept).
* Structures over 200 atoms are dropped and `mp_gap` is subsampled, so numbers are not comparable to the official Matbench leaderboard, and are not meant to be.
* Relaxations reach local minima from fixed starting points, for the MLIPs as for the DFT reference.

## Design

```
data/processed/*.jsonl.gz      structures + targets (environment-neutral)
        │
        ├── envs/.venv-mace    ─┐
        ├── envs/.venv-chgnet  ─┼─ scripts/embed.py ──► cache/embeddings/<encoder>-<hash>/<task>/embeddings.npz
        ├── envs/.venv-orb     ─┤
        └── envs/.venv-analysis ┘  (SOAP, Magpie, texts, MatSciBERT, probes, alignment, figures)
```

* **Encoders are decoupled from analysis.** Each MLIP runs in its own environment (their torch/e3nn pins conflict); they communicate only through files.
* **Cache keys are content hashes** of encoder name, parameters and package version. Changing anything recomputes; nothing is silently reused. Results carry a probe-version guard.
* **Every long job is resumable** and logs failures instead of dying.

| Encoder | Architecture | Pretraining data |
|---|---|---|
| `mace_mp_small` | equivariant MPNN | MPtrj (Materials Project) |
| `chgnet` | graph + charge/magmom | MPtrj |
| `orb_v3_direct_omat` | non-equivariant GNS | OMat24 (not Materials Project) |
| `soap_geom` | single-species SOAP | geometry only |
| `magpie` | elemental statistics | composition only |

## Reproduce

```bash
brew install uv
bash envs/setup_envs.sh                      # analysis, mace, chgnet, orb (Python 3.12)
export PYTHONUNBUFFERED=1; A=envs/.venv-analysis/bin/python

# data, texts, embeddings
$A scripts/prepare_data.py
$A scripts/generate_texts.py --tasks mp_gap --workers 8
envs/.venv-mace/bin/python   scripts/embed.py --encoder mace_mp_small      --tasks all
envs/.venv-chgnet/bin/python scripts/embed.py --encoder chgnet             --tasks all
envs/.venv-orb/bin/python    scripts/embed.py --encoder orb_v3_direct_omat --tasks all
$A scripts/embed.py --encoder soap_geom --tasks all
$A scripts/embed.py --encoder magpie    --tasks all

# Module 1
$A scripts/run_probes.py && $A scripts/summarize_probes.py && $A scripts/compare_reps.py

# Module 2
$A scripts/embed_texts.py --subset 10000 --device mps
$A scripts/train_align.py && $A scripts/summarize_align.py

# Module 3 (needs the thesis data; set paths in configs/lpsco.local.yaml)
$A scripts/prepare_lpsco.py
envs/.venv-mace/bin/python scripts/relax_lpsco.py --model mace_mp_small   # likewise chgnet, orb
$A scripts/analyze_lpsco.py

$A scripts/make_figures.py
$A -m pytest -q
```

## Author

Francesco Modica, MSc Applied Physics, TU Delft. Module 3 uses DFT data from my MSc thesis on oxygen-doped argyrodite solid electrolytes (Storage of Electrochemical Energy group).

## License

MIT
