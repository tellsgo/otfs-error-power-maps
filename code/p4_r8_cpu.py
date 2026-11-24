"""P4 round 8 (CPU): decision contamination of the local map at its own scale, regression estimate.  For the widths chosen
in round 7 (v22: 9 bins at 15 dB, 3 at 20 dB), the local map from the decision residual against the one from the true-data
residual, per bin, frame and receive antenna: mean, RMSE and 5/95th percentiles of the level ratio in dB and the
correlation of log levels, for all frames and split by whether the first pass had any bit error.  Same paired frames.
  python p4_r8_cpu.py OUT.json"""
import json, math, sys, zlib, torch
import torch.nn.functional as F
from otfs5.anchor import AnchorBank
from otfs5.diffusion import alphas_for, ddim_sample, regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario
from otfs5.uncertainty import spec
import os; dev = os.environ.get('OTFS_DEV', 'cuda'); torch.set_num_threads(int(os.environ.get('OTFS_THREADS', '12'))); R = '__OTFS_ROOT__/runs_v22'; P = '__OTFS_ROOT__/paths'; N, M = 64, 128
LAMS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
LAMS_ON = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
WS = (0, 1, 2, 4)
OUT = sys.argv[1]
link = Link(layout=get_layout('std'), data_tx=(0,)); anc = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=(15.0, 20.0), device=dev)
rn, rsc, _ = load_net(f'{R}/reg_std_ss_v800/best.pt', dev=dev)

Ep = link.layout.Ep
kk = torch.arange(N, device=dev); ll = torch.arange(M, device=dev)
DK = torch.minimum(kk, N - kk)[:, None]; DL = torch.minimum(ll, M - ll)[None, :]
BAND = {w: (DK <= w) | (DL <= w) for w in WS}

def estimate(kind, d, b):
    A = anc(d['Hls'], d['snr_db'])
    if kind == 'lmmse':
        return A
    if kind == 'reg':
        return regress(rn, A, d['snr_db'], rsc)
    gm = torch.Generator(device=dev); gm.manual_seed(1000 + b)                       # one trailing DDIM step
    return ddim_sample(dn, A, d['snr_db'], dsc, ab, gen=gm, t_start=[999], pred=dcfg.get('pred', 'v'))

def prep(d, Hh):
    P_ = torch.zeros_like(d['X']); amp = math.sqrt(Ep)
    for u in range(link.nt):
        P_[:, u, link.layout.kp % N, (link.layout.lp + u * link.layout.dl) % M] = amp
    Hf = torch.fft.fft2(Hh); Z = torch.fft.fft2(d['Y']) - torch.einsum('brtkl,btkl->brkl', Hf, torch.fft.fft2(P_))
    K = float((~d['guard']).sum()); noise = 10.0 ** (-d['snr_db'] / 10.0) * N * M
    return Z, Hf[:, :, 0], K, noise

def equalise(Z, h, q, K, guard):
    xf = (h.conj() * Z / q).sum(1) / ((h.abs().pow(2) / q).sum(1) + 1.0 / K)
    xh = torch.fft.ifft2(xf); bh = torch.stack([(xh.real < 0), (xh.imag < 0)], -1).long()
    s = ((1 - 2 * bh[..., 0]) + 1j * (1 - 2 * bh[..., 1])) / math.sqrt(2)
    return bh, torch.where(guard[None], torch.zeros((), dtype=s.dtype, device=dev), s).to(torch.complex64)

def levels(E2, kind, w):
    if kind == 'scalar':
        return E2.mean((-1, -2), keepdim=True).expand_as(E2)
    if kind == 'band':
        B = BAND[w]; inb = (E2 * B).sum((-1, -2), keepdim=True) / B.sum(); outb = (E2 * ~B).sum((-1, -2), keepdim=True) / (~B).sum()
        return torch.where(B, inb, outb)
    if kind == 'tile':                                         # w tiles per axis, regular grid of the 2D-DFT plane
        sh = E2.shape; x = E2.reshape(-1, 1, N, M)
        t = F.avg_pool2d(x, (N // w, M // w)); return F.interpolate(t, size=(N, M), mode='nearest').reshape(sh)
    if kind == 'smooth':                                       # per-bin w x w circular moving average
        sh = E2.shape; x = E2.reshape(-1, 1, N, M); p = w // 2
        x = F.pad(x, (p, p, p, p), mode='circular'); return F.avg_pool2d(x, w, stride=1).reshape(sh)

def errs(bh, d):
    return ((bh != d['bits'][:, 0]) & (~d['guard'])[None, :, :, None]).flatten(1).sum(1).cpu()

def boot_ratio(a, b, users, n=2000):
    g = torch.Generator().manual_seed(0); r = []
    u, inv = torch.unique(users, return_inverse=True); U = len(u)
    A = torch.zeros(U, dtype=torch.float64).index_add_(0, inv, a); B = torch.zeros(U, dtype=torch.float64).index_add_(0, inv, b)
    for _ in range(n):
        i = torch.randint(0, U, (U,), generator=g); r.append(A[i].sum() / B[i].sum())
    r = torch.tensor(r).double(); return [float(a.sum() / b.sum()), r.quantile(0.025).item(), r.quantile(0.975).item()]

def offline_spec(scen, snr, est, nb=16):
    g = torch.Generator(device=dev); g.manual_seed(77); sp = 0
    for b in range(nb):
        d = scen.draw(64, g, snr=snr); sp = sp + spec(estimate(est, d, b) - d['H']) / nb
    return sp

WSEL = {15.0: 9, 20.0: 3}                                  # v22 round-7 selection (16384 frames)
res = {}
scens = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link, (30.0, 500.0)),
         'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link, (30.0, 500.0))}
with torch.no_grad():
    for snr, w in WSEL.items():
        for spn, scen in scens.items():
            R_all, R_err, R_ok, LD, LG = [], [], [], [], []
            for b in range(16):
                gg = torch.Generator(device=dev); gg.manual_seed(zlib.crc32(repr((spn, 'p4r5') + (b,)).encode()) % (2**31))
                d = scen.draw(64, gg, snr=snr); Hh = estimate('reg', d, b)
                Z, h, K, noise = prep(d, Hh); nz = noise[:, None, None, None]
                bh0, s0 = equalise(Z, h, nz.expand_as(Z.real), K, d['guard']); e0 = errs(bh0, d)
                E2 = (Z - h * torch.fft.fft2(s0)[:, None]).abs().pow(2)
                Dtrue = torch.fft.fft2(d['X'][:, 0] * (~d['guard'])[None]); G2 = (Z - h * Dtrue[:, None]).abs().pow(2)
                ld, lg = levels(E2, 'smooth', w), levels(G2, 'smooth', w)
                r = 10 * torch.log10(ld / lg)                                                   # [B, r, N, M]
                flag = (e0 > 0).to(dev)
                R_all.append(r.flatten().cpu()); R_err.append(r[flag].flatten().cpu()); R_ok.append(r[~flag].flatten().cpu())
                LD.append(torch.log10(ld).flatten().cpu()); LG.append(torch.log10(lg).flatten().cpu())
            def st(x):
                x = torch.cat(x).double(); idx = torch.randperm(len(x))[:2_000_000]
                return dict(n=len(x), mean_db=x.mean().item(), rmse_db=x.pow(2).mean().sqrt().item(), p05=x[idx].quantile(0.05).item(), p95=x[idx].quantile(0.95).item()) if len(x) else None
            ld_, lg_ = torch.cat(LD).double(), torch.cat(LG).double(); idx = torch.randperm(len(ld_))[:2_000_000]
            res[f'{spn}_snr{snr:g}'] = dict(width=w, all=st(R_all), frames_with_errors=st(R_err), frames_without_errors=st(R_ok),
                                            corr_log=torch.corrcoef(torch.stack([ld_[idx], lg_[idx]]))[0, 1].item())
            print(spn, snr, res[f'{spn}_snr{snr:g}'], flush=True)
    json.dump(res, open(OUT, 'w'), indent=1)
