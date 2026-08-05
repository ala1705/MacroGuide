<div align="center">

# 💍 MacroGuide

### Topological Guidance for Macrocycle Generation

[![Paper](http://img.shields.io/badge/Paper-arxiv.2602.14977-B31B1B.svg)](https://arxiv.org/abs/2602.14977)
[![ICML 2026](https://img.shields.io/badge/ICML-2026-blue)](https://icml.cc/)
[![Python](https://img.shields.io/badge/Python_3.10--3.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch_2.1+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1+-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![PoseBusters](https://img.shields.io/badge/PoseBusters-0.4.6_for_repro-8a2be2)](https://github.com/maabuu/posebusters)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

<img src="assets/macroguide.gif" alt="A point cloud denoising into a macrocycle under topological guidance" width="420"/>

<sub><em>💍 A noisy point cloud closing into a macrocycle, one denoising step at a time.</em></sub>

</div>

> 📄 &nbsp;**Paper:** &nbsp;MacroGuide: Topological Guidance for Macrocycle Generation
>
> 👥 &nbsp;**Authors:** &nbsp;Alicja Maksymiuk\* · Alexandre Duplessis\* · Michael Bronstein · Alexander Tong · Fernanda Duarte · İsmail İlkan Ceylan &nbsp;&nbsp;<sub>(\*equal contribution)</sub>
>
> 🏛️ &nbsp;**Affiliations:** &nbsp;University of Oxford · AITHYRA · ENS Ulm, PSL · TU Wien
>
> ✉️ &nbsp;**Correspondence:** &nbsp;[alicja.maksymiuk@cs.ox.ac.uk](mailto:alicja.maksymiuk@cs.ox.ac.uk)

This repository is the official implementation of [**MacroGuide: Topological Guidance for Macrocycle Generation**](https://arxiv.org/abs/2602.14977), accepted at the **International Conference on Machine Learning (ICML) 2026** — a diffusion guidance mechanism that steers *pretrained* molecular generative models toward macrocycles, with **no retraining and no fine-tuning**.

📓 **Start here:** [`examples/generation_demo.ipynb`](examples/generation_demo.ipynb) runs unconditional and pocket-conditioned generation end to end, with interactive 3D views of the molecules and of the denoising itself.

---

## 🧭 Table of Contents

- [🔭 Overview](#-overview)
- [🧰 Installation](#-installation)
- [📊 Data & Checkpoints](#-data--checkpoints)
- [💍 Generation](#-generation)
- [📈 Evaluation](#-evaluation)
- [🔧 Configuring the Guidance](#-configuring-the-guidance)
- [🔌 Adding a New Base Model](#-adding-a-new-base-model)
- [📂 Repository Layout](#-repository-layout)
- [📚 Citation](#-citation)
- [📜 License](#-license)

## 🔭 Overview

**Macrocycles** — rings of 12 or more heavy atoms — are attractive drug candidates: the ring restricts conformational flexibility, which improves selectivity and binding affinity, and their size allows more protein-ligand contacts. But they are rarely produced by generative models, because they are *rare* (only **0.14%** of GEOM-Drug is macrocyclic) and even finetuning on macrocyclic data does not address the problem.

**MacroGuide** fixes this at *sampling* time. At each denoising step it builds a **Vietoris–Rips complex** from the atom positions, reads off the **persistent homology** diagram, and then nudges the positions to the desired cyclic shape:

| Term | What it asks for | What it controls |
| :--- | :--- | :--- |
| `h1_death` | rings that die in a target window | 💍 **ring size** |
| `h1_birth` | rings closed within bonding distance | ring realism |
| `h0_death` | nothing connects across more than `l_star` | connectedness |

Because it only operates on coordinates, it can be added onto many pretrained 3D diffusion samplers. We demonstrate it on two models here:

| Base model | Setting |
| :--- | :--- |
| 🧪 [**MolDiff**](https://github.com/pengxingang/MolDiff) | unconditional 3D molecule generation |
| 🎯 [**MolSnapper**](https://github.com/oxpig/MolSnapper) | pocket-conditioned generation (protein + pharmacophores) |

### ✨ Results

Macrocycle generation goes from **essentially never** to **essentially always**, without trading away quality:

| | Macrocycle rate | with MacroGuide |
| :--- | :---: | :---: |
| 🧪 Unconditional (MolDiff) | 5.3% | **99.7%** &nbsp;<sub>≈20×</sub> |
| 🎯 Pocket-conditioned (MolSnapper) | 0.3% | **99.5%** &nbsp;<sub>≈300×</sub> |

Validity, connectivity, novelty, uniqueness, diversity and PoseBusters checks **match or exceed** the unguided baselines. Want two rings instead of one? Set `n_large_rings: 2`.

## 🧰 Installation

Linux x86_64 with an NVIDIA driver supporting CUDA 12.1+, and Python 3.10-3.12.

Install with **either uv or conda**.

| | Pick this if |
| :--- | :--- |
| **⚡ Option A — uv** | you want the shortest path to a working install |
| **🐍 Option B — conda** | you need `--repro` to reproduce the paper's numbers, which uv has no equivalent of |

### ⚡ Option A — uv

```bash
uv sync
```

The environment lands in `.venv`: run things with `uv run`, or activate it. For a different CUDA build, edit the index URL under `[[tool.uv.index]]` and re-run `uv lock`.

### 🐍 Option B — conda

```bash
./setup_env.sh                    # creates conda env "MacroGuideEnv"
conda activate MacroGuideEnv
```

Two conda environments, on purpose:

| Command | Environment | Use it for |
| :--- | :--- | :--- |
| `./setup_env.sh` | `MacroGuideEnv` | 🆕 new work — widest working ranges (torch 2.5, numpy 2.x, rdkit 2026.03, Python 3.11) |
| `./setup_env.sh --repro` | `MacroGuideRepro` | 📌 reproducing the paper — exact pins from `requirements-lock.txt` (torch 2.1.2, numpy 1.26, Python 3.10) |

> [!IMPORTANT]
> Use `--repro` when reproducing paper numbers. There is no uv equivalent.

Pass a name to use a different one: `./setup_env.sh my-env-name`.

<details>
<summary>🔧 <b>Rather not run the script?</b> The same environment, by hand</summary>

Four commands, equivalent to `./setup_env.sh` without its version checks. For
the `--repro` environment use the script, since it pins every package from
`requirements-lock.txt`.

```bash
conda create -n MacroGuideEnv python=3.11 -y && conda activate MacroGuideEnv
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e . --no-deps
```

**Picking the CUDA build.** A wheel bundles its own CUDA runtime and only needs
a driver at least as new, and drivers are backward compatible, so `cu121` runs
on anything reporting CUDA 12.1 or later in `nvidia-smi`. Very recent GPUs are
the exception, since their architecture is missing from an older build and torch
fails with `no kernel image is available`. There, take the index URL for your
card from [pytorch.org](https://pytorch.org/get-started/locally/) and use the
same tag for `./setup_env.sh` as `MACROGUIDE_CUDA=cu124 ./setup_env.sh`. Do not
compare your card against `torch.cuda.get_arch_list()`: CUDA is binary
compatible across minor versions within an architecture, so an `sm_89` card runs
a build listing only `sm_80` and `sm_86`.

The editable install in the last step is what puts `macroguide`, `MolDiff` and
`MolSnapper` on the path. No compiled PyG extension is needed: `macroguide.compat`
routes the scatter ops through `torch_geometric.utils`, and nothing on the
sampling path calls `knn_graph` or `radius_graph`.

</details>

## 📊 Data & Checkpoints

### 🏋️ Checkpoints

Weights are not in git. Download `MolDiff.pt` from the [upstream MolDiff release](https://drive.google.com/drive/folders/1zTrjVehEGTP7sN3DB5jaaUuMJ6Ah0-ps) into `ckpt/`:

```text
ckpt/
└── MolDiff.pt
```

### 🧬 Pockets

The already-included **1h00** pocket is in `data/example_1h00/`, so pocket-conditioned sampling needs **no data download**. It still needs `ckpt/MolDiff.pt`, which is a manual download.

<details>
<summary>📦 <b>Optional:</b> the CrossDocked pocket set, for the full conditional benchmark</summary>

Download the DecompDiff `test_set.zip` + `test_index.pkl` from the [DecompDiff data folder](https://drive.google.com/drive/folders/1z74dKcDKQbwpo8Uf8EJpGi12T4GCD8_Z), process them with MolSnapper's `prepare_data_cd.py`, and lay the result out as:

```text
data/crossdocked/
├── test_mol.sdf       # reference ligands (one per pocket)
├── test_pockets.pkl   # pocket atom coordinates
└── test_table.csv     # uuid / molecule_name index
```

`data/` is git-ignored apart from `example_1h00/`, so these stay local. Then use the `molsnapper_crossdocked_*` configs, which sweep every pocket and condition on 12 pharmacophore points computed per reference ligand.

</details>

### 📚 GEOM-Drug (only for novelty & diversity)

Novelty and diversity are measured against GEOM-Drug, the base model's training distribution. Every other metric runs without it, so this is only needed to reproduce those two columns.

<details>
<summary>📦 <b>Optional:</b> the GEOM-Drug reference set</summary>

Download `geom_drug.tar.gz` (~2 GB) from the [upstream MolDiff data release](https://drive.google.com/drive/folders/1WkYIv471SjVwQe6_FfDxFOPC7dSnPY9c) and unpack it with `tar -zxvf`:

```text
data/geom_drug/
├── mol_summary.csv
├── split_by_molid.pt
├── processed.lmdb
└── processed_molid2idx.pt
```

Then point evaluation at it:

```bash
python scripts/evaluate.py outputs/my_run --metrics all --reference-root data/geom_drug
```

Those four files are all you need. The first run that uses novelty or diversity computes a fingerprint per training molecule and caches it alongside them as `train_smiles.pt`, `train_finger.pkl` and the matching `val_*` pair, so that run is slow and later ones are not, and the directory has to be writable. To process from the raw SDFs instead, see the upstream `sdf.tar.gz` route (~28 GB unpacked).

</details>

## 💍 Generation

```bash
# 💍 the main method: one macrocycle-sized ring, 30 heavy atoms
python scripts/sample_moldiff.py --config configs/sample/moldiff_macroguide.yml

# 🧪 unguided baseline, for comparison
python scripts/sample_moldiff.py --config configs/sample/moldiff_baseline.yml

# 🎯 pocket-conditioned, on the 1h00 pocket in data/example_1h00/
python scripts/sample_molsnapper.py --config configs/sample/molsnapper_macroguide.yml

# 🎯 ...across the whole CrossDocked pocket set instead
python scripts/sample_molsnapper.py --config configs/sample/molsnapper_crossdocked_macroguide.yml
```

Sweep a single setting without writing a config file:

```bash
python scripts/sample_moldiff.py --config configs/sample/moldiff_macroguide.yml \
    --set guidance.n_large_rings=2 guidance.h1_death.d_max=5.5
```

### 📁 Where output goes

Each run writes one directory under `outputs/`, named `{mode}_{config}_{timestamp}`:

```text
outputs/unconditional_moldiff_macroguide_20260723_160318/
├── run.json          # ⭐ what ran, on what, how it went
├── config.yml        # the RESOLVED config, after includes and --set
├── log.txt
├── SMILES.txt
├── macrocycle_flags.txt
├── sdf/
└── samples_all.pt
```

`run.json` holds seed, device, checkpoint, git revision, library versions, the **fully-resolved guidance** and result counts, rewritten every batch so a job that dies keeps its counts at `status: running`. Conditional runs nest per pocket: `sdf/<uuid>/` and one `samples_<uuid>.pt` each.

```bash
python scripts/list_runs.py                     # newest first
python scripts/list_runs.py --status running    # crashed or live jobs
python scripts/list_runs.py --mode conditional
```

## 📈 Evaluation

The samplers print the headline rates on every run: validity, connectivity, successfulness, macrocycle rate. Everything else is mix-and-match afterwards:

```bash
python scripts/evaluate.py outputs/my_run --metrics all,-posebusters   # the common case
python scripts/evaluate.py outputs/my_run --metrics all                # incl. PoseBusters
python scripts/evaluate.py outputs/my_run --max-cost cheap             # cap by cost
python scripts/evaluate.py --list-metrics                              # what's available
```

Results land in `metrics.json` per run, headline numbers folded back into `run.json`.

### 🧮 Populations are explicit

The populations are nested and named:

```text
generated ⊃ valid ⊃ connected ⊃ successful ⊃ macrocyclic
```

Each metric declares the population it is defined on and the runner hands it exactly that subset, so a metric never filters for itself. **Every number is reported with its denominator.**

### 💰 Cost tiers

| Tier | Contains |
| :--- | :--- |
| `instant` | the headline rates (always printed) |
| `cheap` | rings, atom types, macrocycle-Lipinski, pharmacophore satisfaction |
| `moderate` | novelty & diversity (needs GEOM-Drug) |
| `expensive` | PoseBusters |

> [!NOTE]
> **PoseBusters results depend on the PoseBusters and RDKit versions.** The paper used PoseBusters 0.4.6 with RDKit 2026.03.1, and `requirements-lock.txt` pins both, so `./setup_env.sh --repro` reproduces it. `requirements.txt` pins neither, so on the generic environment install both by hand. Any version is fine as long as everything you compare was measured with the same one.

### 📐 What the RDKit version changes

`internal_steric_clash` compares each non-covalent atom pair against a lower bound from `rdDistGeom.GetMoleculeBoundsMatrix`, and 2026.03.5 relaxed those bounds. It is the only check RDKit moves, and it moves it a long way: roughly a quarter of unconditional molecules flip from fail to pass, taking all-tests-pass up with them by a similar margin. An unpinned install may well resolve to 2026.03.5, so a run measured there is not comparable with one measured below it.

Below 2026.03.5 the results are stable: the paper's 2026.03.1 and 2026.03.4 agree on every check, within the run-to-run variation that `internal_energy` shows from generating a conformer ensemble.

Pocket runs shift least. There `minimum_distance_to_protein` is the binding constraint instead, and RDKit does not touch it.

MacroGuide scores higher than its base model in both settings, under either release.


## 🔧 Configuring the Guidance

The guidance is **fully described by config**, with no forked loss functions. Every ablation in the paper is one of the three terms switched off:

```yaml
include: macroguide.yml
guidance:
  h0_death:
    enabled: false     # that's the whole ablation
```

Run configs compose with `include:`, so a variant is a two-line override. [`configs/guidance/macroguide.yml`](configs/guidance/macroguide.yml) is the fully commented default.

<details>
<summary>🔧 <b>The full config key list</b></summary>

| Key | Meaning |
| :--- | :--- |
| `model` | `macroguide` or `none` |
| `strength` | overall multiplier on the displacement |
| `from_step`, `every` | when and how often to guide |
| `n_large_rings` | how many large rings to build (`1` = macrocycle) |
| `h1_birth.l_star` | rings should close within bonding distance (2 A) |
| `h1_death.d_min/d_max` | 💍 the window that **sets ring size** |
| `h0_death.l_star` | nothing connects across more than `l_star` |
| `h0_death.clamp/scale` | H0 gradient post-processing (base-model specific) |
| `size.n_atoms` | heavy-atom count |

</details>

## 🔌 Adding a New Base Model

The guidance sees only atom positions and the batch assignment, so attaching it
to another diffusion model is a small edit to that model's sampling loop:

```python
from macroguide import GuidanceConfig, MacroGuide

guide = MacroGuide(GuidanceConfig.from_dict(config.guidance))
...
if guide.active_at(step):
    with torch.enable_grad():
        pos_in = pos_pert.detach().requires_grad_(True)
        pos_prev = pos_prev + guide.delta(pos_in, batch_node)
```

Two things to watch out for. Neither raises an error:

**The positions you hand in must carry gradient.** `delta` differentiates the
topological loss with respect to `pos_in`, so `pos_in` has to be a leaf tensor
with `requires_grad=True`, created inside `torch.enable_grad()`. Samplers usually
run under `torch.no_grad()` and often hand back a position tensor that is a view,
a slice or an in-place update of one, none of which reach autograd. When that
happens the loss comes back with `requires_grad=False`, `MacroGuide._grad`
returns zeros, and generation proceeds with **the guidance silently doing
nothing**. There is no warning. Check it once, on the first guided step: assert
`pos_in.is_leaf and pos_in.requires_grad`, then confirm
`guide.delta(...).abs().max() > 0`.

**The thresholds are absolute distances, so whatever you hand in has to be in
Angstroms.** `h1_death.d_min/d_max` (4.45-5.05 A) and both `l_star` values are
read against `pos_in` as given, and the defaults were tuned on MolDiff, which
denoises in Angstroms and holds its coordinate scale roughly constant: measured
on a 30-atom trajectory, the radius of gyration is 1.75 A at the first step and
then stays within 3.4-3.9 A for the remaining 1000. Two ways another model
departs from that, needing different handling:

- **It denoises in Angstroms, at a different scale.** Samples that start far
  more compact or far more spread out present a cloud of a different size to the
  same fixed window, and rings land at the wrong size or never close. Measure the
  radius of gyration across your own run and multiply the four distance settings
  by the ratio to MolDiff's.
- **It does not denoise in Angstroms at all.** Many samplers standardise the
  coordinates, denoise in that whitened space, and restore the scale at the end;
  others work in a learned latent. There the tensor at the guidance point is not
  a distance in any chemical sense and no choice of threshold is meaningful.
  Convert instead of rescaling: undo the normalisation on the way in, and undo it
  on the way out, since `delta` returns a displacement in the same space it was
  given.

  ```python
  pos_A = pos_norm * scale + shift             # into Angstroms
  pos_in = pos_A.detach().requires_grad_(True)
  pos_prev = pos_prev + guide.delta(pos_in, batch_node) / scale
  ```

  Read `scale` from the sampler at that step rather than fixing a constant. If
  the normalisation is per-step or per-molecule, a single multiplier on the
  thresholds cannot express it.

## 📂 Repository Layout

```text
.
├── src/
│   ├── macroguide/       # ⭐ the guidance itself — base-model-agnostic
│   │   ├── guidance.py   #   the entry point both base models call
│   │   ├── terms.py      #   the three topological terms
│   │   ├── topology.py   #   Vietoris–Rips persistence
│   │   ├── metrics/      #   evaluation, by population and cost tier
│   │   └── viz/          #   interactive py3Dmol views
│   ├── MolDiff/          # base model 1 (upstream, minimally rewired)
│   └── MolSnapper/       # base model 2 (upstream, minimally rewired)
├── configs/
│   ├── base/             # per-base-model defaults
│   ├── guidance/         # the main method + ablations
│   └── sample/           # run configs = base model + guidance preset
├── scripts/              # sample_moldiff.py, sample_molsnapper.py, evaluate.py
├── examples/             # generation_demo.ipynb
├── ckpt/                 # checkpoints (not in git)
└── data/                 # example_1h00/ is in git; the rest is local
```

## 📚 Citation

If you build on this work, cite:

```bibtex
@inproceedings{maksymiuk2026macroguide,
  title     = {{MacroGuide: Topological Guidance for Macrocycle Generation}},
  author    = {Maksymiuk, Alicja and Duplessis, Alexandre and Bronstein, Michael
               and Tong, Alexander and Duarte, Fernanda and Ceylan, {\.I}smail {\.I}lkan},
  booktitle = {Forty-third International Conference on Machine Learning},
  year      = {2026},
  url       = {https://arxiv.org/abs/2602.14977},
  eprint    = {2602.14977},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## 📜 License

Released under the MIT License — see [LICENSE](./LICENSE). The vendored `src/MolDiff/` and `src/MolSnapper/` retain their original upstream MIT licenses and READMEs.
