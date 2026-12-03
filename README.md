# Label-Free Error-Power Maps for Single-Stream MIMO-OTFS Detection with Learned Channel Estimates

Code for the paper of the same title (under review). The preprint link will be added here. Archived on Zenodo: https://doi.org/10.5281/zenodo.24766920.

Learned MIMO-OTFS channel estimators are judged by mean squared error, while detectors model their error with at most one scalar power. On ray-traced 4x4 links that carry one data stream, the error power of regression, diffusion and linear estimators concentrates on two adjacent rows of the two-dimensional Fourier plane, the zero-frequency row and row +1, and this location carries over to an unseen city. An offline error map measured on the training cities lowers the bit error rate against the tuned scalar model, and a label-free map measured on each frame from the first-pass equalization residual lowers it further, without true channels during detection.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Simulator and models (`otfs5/` is the shared library, the other scripts are the experiments of this paper) |
| `paths/` | DeepMIMO v3 ray-tracing paths, nine cities, New York held out as the unseen city (see `paths/README.md` for terms) |
| `configs/runs/` | Training configuration of every network of the paper (the `config.json` saved at training time) |
| `pipeline/` | The one-command steps: `train_run.py` trains, `steps.sh` evaluates, `check_results.py` compares |
| `reference_results/` | The raw results behind the numbers in the paper, to compare your run against |
| `results/v22/`, `runs_v22/`, `lmmse_v22/` | Created by a run: results, networks, LMMSE anchors |

## Environment

Linux with an NVIDIA GPU. The results of the paper were obtained on an RTX PRO 6000 with 96 GB.

```
conda create -n otfs python=3.10 -y && conda activate otfs
# install torch 2.9.1 for your CUDA version from https://pytorch.org, then:
pip install -r requirements.txt
```

## Reproduce

```
bash run_all.sh smoke                     # environment check: minutes on a GPU, about half an hour with OTFS_DEV=cpu
bash run_all.sh weights                   # download the trained networks of the paper (GitHub release asset)
bash run_all.sh eval && bash run_all.sh check   # rerun every evaluation and compare with the paper
bash run_all.sh                           # or the full reproduction: train every network, evaluate, compare
```

The stages can also be run one at a time: `train`, `eval`, `check`. `CUDA_VISIBLE_DEVICES` picks the GPU and `PY` the python, for example

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

Rerunning the same command after an interruption continues where it stopped: finished networks (a `DONE` file in their folder) and existing results are skipped, and a network that was half trained resumes from `last.pt`. Run long jobs inside `tmux` or `screen`.

## Compute

Training all 5 networks of the paper takes about 29 GPU hours on one GPU (about 0.5 s per step), plus a few hours for anchors and evaluation. With `run_all.sh weights` the training is skipped and only the evaluation remains: building the anchors and rerunning every evaluation still takes a few GPU hours and tens of GB of disk. The LMMSE anchors are cached per SNR in `lmmse_v22/` and can take tens of GB of disk; building the joint anchor needs at least 48 GB of GPU memory.

## Results and the paper

The rows follow the submitted letter.

| In the paper | Result file (`results/v22/`, reference in `reference_results/`) |
|---|---|
| Structure of the error spectrum (figure, row through the origin) and the NMSE of the single-stream estimators | p4_spectra_ss.npz, p4_ss_nmse.json, p4_origin.json |
| Uncertainty of the diffusion and regression estimates | p4_unc.json, p4_unc_b.json, p4_unc_ss.json, p4_unc_ss_v2.json |
| Weight tuning of the error-aware combiner | p4_r3.json, p4_r3_n2048.json |
| Offline models: permutation and shift controls (16,384 frames) | p4_r4_n16384.json |
| Offline and online band models and the tile maps, main BER table (16,384 frames) | p4_r5_n16384.json, p4_r6_n16384.json |
| Local online map (16,384 frames) | p4_r7_n16384.json |
| Decision errors in the local map, at the widths selected for the local map (CPU) | p4_r8_w3.json |
| Per-bin rank of the 4x4 channel (why one data stream) | rank_stats.json |

`bash run_all.sh check` compares every result file with its reference and lists the largest difference. Retrained networks and a different GPU give small differences, typically a few hundredths to a tenth of a dB; the conclusions of the paper should not change.

## Notes

- Every command behind a result is in `pipeline/steps.sh`, in the order of the paper, and can be copied out and run on its own.
- Steps marked `(CPU)` run on the CPU as in the paper (`OTFS_DEV=cpu`). CPU and GPU random generators draw different test frames, so compare those steps with the CPU reference values.
- v22 (this version, release v1.2): the path power of the ray-traced paths is linear (watts), and `sim.py` now takes its square root as the amplitude. Earlier versions treated it as dB, which gave every path nearly the same amplitude. All networks were retrained and every evaluation was rerun; `configs/runs/` holds the new training records. The equalization tables now use 16,384 test frames per entry (`*_n16384.json`), and the decision-error check uses the widths selected for v22 (`p4_r8_w3.json`).

## License

Code: MIT (see `LICENSE`). Ray-tracing paths: see `paths/README.md`.
