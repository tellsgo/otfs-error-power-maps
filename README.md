# Label-Free Error-Power Maps for Equalizing Learned MIMO-OTFS Channel Estimates

Code for the paper of the same title (under review). The preprint link will be added here.

Learned MIMO-OTFS channel estimates carry errors, and an equalizer should know where in the delay-Doppler grid the error power lies. The paper first measures the error-power spectrum offline (a cross-shaped band along the zero-frequency row and column), then gives a label-free local error-power map estimated online from decision residuals. Equalizing with it lowers the bit error rate; the paper also analyses the contamination caused by decision errors.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Simulator and models (`otfs5/` is the shared library, the other scripts are the experiments of this paper) |
| `paths/` | DeepMIMO v3 ray-tracing paths, nine cities, New York held out as the unseen city (see `paths/README.md` for terms) |
| `configs/runs/` | Training configuration of every network of the paper (the `config.json` saved at training time) |
| `pipeline/` | The one-command steps: `train_run.py` trains, `steps.sh` evaluates, `check_results.py` compares |
| `reference_results/` | The raw results behind the numbers in the paper, to compare your run against |
| `results/v21/`, `runs_v21/`, `lmmse_v21/` | Created by a run: results, networks, LMMSE anchors |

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
bash run_all.sh weights                   # download the trained networks of the paper (166 MB release asset)
bash run_all.sh eval && bash run_all.sh check   # rerun every evaluation and compare with the paper
bash run_all.sh                           # or the full reproduction: train every network, evaluate, compare
```

The stages can also be run one at a time: `train`, `eval`, `check`. `CUDA_VISIBLE_DEVICES` picks the GPU and `PY` the python, for example

```
CUDA_VISIBLE_DEVICES=0 PY=~/miniconda3/envs/otfs/bin/python bash run_all.sh
```

Rerunning the same command after an interruption continues where it stopped: finished networks (a `DONE` file in their folder) and existing results are skipped, and a network that was half trained resumes from `last.pt`. Run long jobs inside `tmux` or `screen`.

## Compute

Training all 5 networks of the paper takes about 29 GPU hours on one GPU (about 0.5 s per step), plus a few hours for anchors and evaluation. With `run_all.sh weights` the training is skipped and only the evaluation remains: building the anchors and rerunning every evaluation still takes a few GPU hours and tens of GB of disk. The LMMSE anchors are cached per SNR in `lmmse_v21/` and can take tens of GB of disk; building the joint anchor needs at least 48 GB of GPU memory.

## Results and the paper

Table numbers refer to the submitted version.

| In the paper | Result file (`results/v21/`, reference in `reference_results/`) |
|---|---|
| Offline error spectra and the uncertainty of diffusion and regression estimates | p4_unc*.json, p4_spectra_ss.npz, p4_ss_nmse.json |
| Origin of the error spectrum (in-window and out-of-window) | p4_origin.json |
| Equalization tables (weight tuning, permutation and shift controls, band models, online residual map, local map) | p4_r3.json, p4_r3_n2048.json, p4_r4.json, p4_r5.json, p4_r6.json, p4_r7.json |
| Decision contamination of the local map (CPU) | p4_r8.json |
| Singular-mode energy | rank_stats.json |

`bash run_all.sh check` compares every result file with its reference and lists the largest difference. Retrained networks and a different GPU give small differences, typically a few hundredths to a tenth of a dB; the conclusions of the paper should not change.

## Notes

- Every command behind a result is in `pipeline/steps.sh`, in the order of the paper, and can be copied out and run on its own.
- Steps marked `(CPU)` run on the CPU as in the paper (`OTFS_DEV=cpu`). CPU and GPU random generators draw different test frames, so compare those steps with the CPU reference values.

## License

Code: MIT (see `LICENSE`). Ray-tracing paths: see `paths/README.md`.
