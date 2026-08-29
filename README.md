<div align="center">


<h3>SPECTRA: Subspace-Preserving Embedding Calibration, Transport, and Replay for Fully Few-Shot Class-Incremental Audio Classification</h3>

[![arXiv](https://img.shields.io/badge/Paper-arXiv-red.svg)](https://arxiv.org/pdf/2608.25054)

</div>

![method](images/spectra.png)

SPECTRA tackles **Fully Few-Shot Class-Incremental Audio Classification (FFCAC)** — recognising new sound classes from only a handful of labelled examples per session, without forgetting old classes and without any large base dataset. SPECTRA has 3 main componenets:

1. **Embedding adapter** — a lightweight trainable residual-FFN block that calibrates the frozen ALM embeddings to the task.
2. **Subspace feature replay** — an exemplar-free anti-forgetting scheme that rehearses old classes by sampling from the low-rank SVD subspace of their stored support features (no raw audio retained).
3. **Transductive optimal transport (OT-EM)** — a test-time prototype refinement using the unlabelled query batch.

Our central finding: the **low-rank *structure* of the replay** is what matters — it significantly outperforms matched-variance isotropic Gaussian replay. SPECTRA improves average accuracy and reduces forgetting over TAPE on **NSynth-100, FSC-89, and LS-100**.

---

## Method at a glance

For each incremental session, an audio clip is encoded by a **frozen** audio–language model (PENGI) into a 1024-d embedding, then:

```
x → adapter g(x) → TAPE closed-form transform P → cosine to class prototypes
```

- **Training** updates only the adapter and the classifier head (learned prototypes + reference anchors). The loss is cross-entropy on the new-class support features **plus** a replay term on synthetic old-class features `x̃ = μ_c + Σ_j z_j (U_c)_j`, where `U_c` are the top-k right singular vectors of the class's centred support memory and `z_j ~ N(0, σ_j²)`.
- **Inference** applies the transductive OT-EM step (Sinkhorn-balanced assignment of the query batch + prototype update) before cosine classification. No gradients.

With all SPECTRA flags off, the code reproduces vanilla TAPE exactly.

---

## Attribution

This repository is a derivative of **TAPE** (Gao *et al.*, CVPR 2026) and reuses its frozen-ALM pipeline; it also depends on **[PENGI](https://github.com/microsoft/Pengi)** and borrows from **[PALM](https://github.com/asif-hanif/PALM)**. Please cite TAPE and PENGI alongside this work.

---

## Installation

```bash
git clone https://github.com/Jerryaa98/SPECTRA
cd SPECTRA
conda create -n spectra python=3.7 && conda activate spectra
pip install -r requirements.txt
```

**PENGI (required, not vendored here).** Place the PENGI package under `pengi/` and download its checkpoint (following the [TAPE](https://github.com/YvoGao/TAPE) instructions):

```bash
wget https://zenodo.org/records/8387083/files/base.pth   # -> pengi/configs/base.pth
```

Also download `bert-base-uncased` and set its path in `pengi/configs/base.yml`.

---

## Datasets

- **NSynth-100** and **FSC-89**: see [FCAC_datasets](https://github.com/chester-w-xie/FCAC_datasets).
- **LS-100 (LBS-100)**: build from LibriSpeech `train-clean-100` with `construct_ls100.py` (the official EDE build script was unavailable, so we reproduce it to spec — 100 speakers, 2 s / 16 kHz segments, 500 train / 50 val / 100 test per speaker). **Note:** our splits are not bit-identical to the published LS-100, so report your own vanilla-TAPE baseline on it.

Set the dataset paths in `loader.py` for your machine.

---

## Running

```bash
bash scripts/run_spectra.sh  Ny   0    # SPECTRA on NSynth, seed 0
bash scripts/run_vanilla.sh  Ny   0    # vanilla TAPE baseline
```

`dataset` ∈ `{Ny, FSC, LBS}`. Equivalently, call `train.py` directly:

```bash
python train.py --dataset Ny --model_name spectra \
  --n_epochs 3 --query 100 --train_batch_size 16 --test_batch_size 200 \
  --session 5 --seed 0 --cuda 0 --do_logging \
  --adapter_expansion 3 \
  --subspace_replay --replay_per_class 20 --replay_weight 1.0 --replay_rank 3 --replay_mode subspace \
  --ot_em_iters 3 --ot_reg 0.1 --ot_sinkhorn_iters 20
```

Key SPECTRA flags (all default OFF → vanilla TAPE):

| Flag | Meaning |
|---|---|
| `--adapter_expansion` | residual-FFN adapter expansion ratio (0 = off; 3 used) |
| `--subspace_replay` | enable exemplar-free subspace feature replay |
| `--replay_per_class` / `--replay_rank` / `--replay_weight` | replay samples per class / SVD rank / loss weight |
| `--replay_mode` | `subspace` (ours) or `gaussian` (ablation baseline) |
| `--ot_em_iters` / `--ot_reg` / `--ot_sinkhorn_iters` | transductive OT-EM steps / Sinkhorn reg / inner iters |

The `aggregate_*.py` and `make_*.py` helpers summarise runs and produce the tables/figures.

---

## Citation

```bibtex
@inproceedings{spectra2026,
  title  = {SPECTRA: Subspace-Preserving Embedding Calibration, Transport, and
            Replay for Fully Few-Shot Class-Incremental Audio Classification},
  author = {Abu Ayoub, Jerry and others},
  year   = {2026}
}
```

Please also cite [TAPE](https://github.com/YvoGao/TAPE) and [PENGI](https://github.com/microsoft/Pengi).
