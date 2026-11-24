#!/bin/bash
# Evaluations behind the paper, in order.  A result that already exists is skipped (delete it to recompute).
# Run through run_all.sh (it sets ROOT and PY).  CPU-only steps use OTFS_THREADS threads (default 16).
set -e
cd "$ROOT/code"; R="$ROOT/runs_v22"; O="$ROOT/results/v22"
ev() { local out="$O/$1"; shift; if [ -f "$out" ]; then echo "[skip] $(basename "$out")"; return; fi
       echo "[eval] $(basename "$out")"; "$@" > "$out.log" 2>&1 || { echo "failed, see $out.log"; exit 1; }; }
CPU="env CUDA_VISIBLE_DEVICES= OTFS_DEV=cpu OTFS_THREADS=${OTFS_THREADS:-16}"
EV="$PY -m otfs5.evaluate"
# error-power maps: offline spectra and uncertainty of the diffusion and regression estimators
ev p4_unc.json $PY -m otfs5.uncertainty --diff $R/diffA_std/best.pt --reg $R/regA_std/best.pt --out $O/p4_unc.json --n 512 --K 8 --S 20 --n_stat 2048
ev p4_unc_b.json $PY -m otfs5.uncertainty --diff $R/diffA_std/best.pt --reg $R/regA_std/best.pt --out $O/p4_unc_b.json --n 512 --K 8 --S 20 --n_stat 1024
ev p4_unc_ss.json $PY -m otfs5.uncertainty --diff $R/diffA_std_ss_v800/best.pt --reg $R/reg_std_ss_v800/best.pt --single_stream --train_speed_hi 800 --speed_hi 500 --out $O/p4_unc_ss.json --n 512 --K 8 --S 20 --n_stat 1024
ev p4_unc_ss_v2.json $PY -m otfs5.uncertainty --diff $R/diffA_std_ss_v800/best.pt --reg $R/reg_std_ss_v800/best.pt --single_stream --train_speed_hi 800 --speed_hi 500 --out $O/p4_unc_ss_v2.json --n 512 --K 8 --S 20 --n_stat 1024
ev p4_ss_nmse.json $EV --out $O/p4_ss_nmse.json --layout std --single_stream --train_speed_hi 800 --methods lmmse --nets diff=$R/diffA_std_ss_v800/best.pt,reg=$R/reg_std_ss_v800/best.pt --steps 1t --n 1024 --snrs 10,20 --speeds 250 --splits test,unseen
ev p4_spectra_ss.npz $PY p4_spectra_ss.py
ev p4_origin.json $PY p4_origin.py
# equalization with the maps: tables of the paper (v22: 16384 test frames, 256 batches; r8 uses the widths selected by r7)
ev p4_r3.json $PY p4_r3.py
ev p4_r3_n2048.json $PY p4_r3.py 32 $O/p4_r3_n2048.json
ev p4_r4_n16384.json $PY p4_r4.py 256 $O/p4_r4_n16384.json
ev p4_r5_n16384.json $PY p4_r5.py 256 $O/p4_r5_n16384.json
ev p4_r6_n16384.json $PY p4_r6.py 256 $O/p4_r6_n16384.json
ev p4_r7_n16384.json $PY p4_r7.py 256 $O/p4_r7_n16384.json
ev p4_r8_w3.json $CPU $PY p4_r8_cpu.py $O/p4_r8_w3.json
ev rank_stats.json $PY rank_stats.py
echo P4 EVALUATIONS DONE
