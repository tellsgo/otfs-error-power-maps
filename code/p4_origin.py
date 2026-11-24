"""P4: where does the cross-shaped error spectrum come from?  Split the DD error of the regression estimate
into the part on the pilot-window support (|k| <= kmax, 0 <= l <= lmax) and the extrapolated part outside it,
and measure the energy share and the spectral range of each part (20 dB, training frames)."""
import os
import sys, json, numpy as np, torch
sys.path.insert(0, '__OTFS_ROOT__/code')
from otfs5.sim import *; from otfs5.anchor import AnchorBank; from otfs5.layouts import get_layout
from otfs5.evaluate import load_net; from otfs5.diffusion import *; from otfs5.uncertainty import spec
dev = os.environ.get('OTFS_DEV', 'cuda'); link = Link(layout=get_layout('std'), data_tx=(0,)); anc = AnchorBank(link, 'std', speed_range=(30.0, 800.0))
rn, rsc, _ = load_net('__OTFS_ROOT__/runs_v22/reg_std_ss_v800/best.pt')
tr = Scenario(PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'train', device=dev), link, (30.0, 500.0))
N, M, km, lm = 64, 128, link.layout.kmax, link.layout.lmax
W = torch.zeros(N, M, device=dev); W[[k % N for k in range(-km, km + 1)], :lm + 1] = 1
band_k = torch.zeros(N, M, device=dev); band_k[:, :lm + 1] = 1          # all Dopplers at the window delays
res = {}
for snr in (10.0, 20.0):
    g = torch.Generator(device=dev); g.manual_seed(77); acc = dict(all=0, win=0, out=0, outband=0, rest=0); en = dict(win=0, out=0, outband=0, rest=0, all=0)
    for _ in range(16):
        d = tr.draw(64, g, snr=snr); A = anc(d['Hls'], d['snr_db']); E = regress(rn, A, d['snr_db'], rsc) - d['H']
        parts = dict(all=E, win=E * W, out=E * (1 - W), outband=E * (1 - W) * band_k, rest=E * (1 - band_k))
        for k, v in parts.items():
            acc[k] = acc[k] + spec(v) / 16; en[k] = en[k] + v.abs().pow(2).sum().item()
    r = {}
    for k, v in acc.items():
        m = v.mean((0, 1)).cpu().numpy(); q = np.percentile(10 * np.log10(m), [1, 50, 99])
        r[k] = dict(energy_share=en[k] / en['all'], range_1_99_db=float(q[2] - q[0]), peak_over_median_db=float(10 * np.log10(m.max() / np.median(m))),
                    row0_col0_share=float((m[0, :].sum() + m[:, 0].sum() - m[0, 0]) / m.sum()))
    res[f'snr{snr:g}'] = r
    print(snr, {k: {a: round(b, 3) for a, b in v.items()} for k, v in r.items()}, flush=True)
json.dump(res, open('__OTFS_ROOT__/results/v22/p4_origin.json', 'w'), indent=1)
