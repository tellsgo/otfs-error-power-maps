"""Per-bin error spectra (2D-DFT domain) of LMMSE, diffusion and regression estimates on training frames."""
import os
import sys, numpy as np, torch
sys.path.insert(0, '__OTFS_ROOT__/code')
from otfs5.sim import *; from otfs5.anchor import AnchorBank; from otfs5.layouts import get_layout
from otfs5.evaluate import load_net; from otfs5.diffusion import *; from otfs5.uncertainty import spec
dev = os.environ.get('OTFS_DEV', 'cuda'); link = Link(layout=get_layout('std'), data_tx=(0,)); anc = AnchorBank(link, 'std', speed_range=(30.0, 800.0)); ab = cosine_alphas_cumprod().to(dev)
dn, dsc, _ = load_net('__OTFS_ROOT__/runs_v22/diffA_std_ss_v800/best.pt'); rn, rsc, _ = load_net('__OTFS_ROOT__/runs_v22/reg_std_ss_v800/best.pt')
tr = Scenario(PathBank('__OTFS_ROOT__/paths', TRAIN_CITIES, 'train', device=dev), link, (30.0, 500.0))
out = {}
for snr in (10.0, 20.0):
    g = torch.Generator(device=dev); g.manual_seed(77); acc = {k: 0 for k in ('lmmse', 'diff', 'reg', 'chan')}
    for _ in range(16):
        d = tr.draw(64, g, snr=snr); A = anc(d['Hls'], d['snr_db'])
        acc['lmmse'] += spec(A - d['H']) / 16
        acc['diff'] += spec(ddim_sample(dn, A, d['snr_db'], dsc, ab, S=1, gen=g, spacing='trailing') - d['H']) / 16
        acc['reg'] += spec(regress(rn, A, d['snr_db'], rsc) - d['H']) / 16
        acc['chan'] += spec(d['H']) / 16
    for k, v in acc.items():
        m = v.mean((0, 1)).cpu().numpy()                       # average over links: [N, M]
        out[f'{k}_{snr:g}'] = m
        q = np.percentile(10 * np.log10(m), [1, 10, 50, 90, 99])
        print(snr, k, 'spectrum dB percentiles 1/10/50/90/99:', np.round(q, 1), 'max/median', round(10*np.log10(m.max()/np.median(m)), 1))
np.savez('__OTFS_ROOT__/results/v22/p4_spectra_ss.npz', **out)
