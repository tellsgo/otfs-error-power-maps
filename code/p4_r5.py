"""P4 round 5 (fresh reviewer): a label-free, per-frame error-variance model that transfers to an unseen city.
Decision-directed band powers: pass 1 equalises with the noise-only weight, the residual e_r[f] = Z_r[f] - h_r[f] D^[f]
(D^ = 2D-DFT of the hard decisions, guard zeroed) measures the disturbance of every bin, and its mean power over the
zero-frequency row/column band (+- w bins) and over the rest gives two numbers per receive antenna and frame.  Pass 2
equalises with q_r[f] = noise + lam (level_r(f) - noise)_+ ; 'it2' repeats the residual step once.  w and lam are chosen on
validation users of the training cities and frozen; the unseen city provides no labels to any online model.
Compared on the same frames with the offline models of round 4 (scalar, spectrum, band, all tuned the same way), the online
scalar (one level per antenna and frame), a genie band model (band powers of the true error of the frame) and an oracle
site-recalibrated spectrum (true channels of the unseen city, for diagnosis only).  Test frames are paired across SNR
(same users, channels, bits and noise realisation; only the noise scale changes).
  python p4_r5.py [NB_TEST] [OUT]"""
import os
import json, math, sys, zlib, torch
from otfs5.anchor import AnchorBank
from otfs5.diffusion import regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario
from otfs5.uncertainty import spec
dev = os.environ.get('OTFS_DEV', 'cuda'); R = '__OTFS_ROOT__/runs_v21'; P = '__OTFS_ROOT__/paths'; N, M = 64, 128
LAMS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
LAMS_ON = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)                   # scaling of the measured excess over the noise
WS = (0, 1, 2, 4)
NB_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 32
OUT = sys.argv[2] if len(sys.argv) > 2 else '__OTFS_ROOT__/results/v21/p4_r5.json'
link = Link(layout=get_layout('std'), data_tx=(0,)); anc = AnchorBank(link, 'std', speed_range=(30.0, 800.0))
rn, rsc, _ = load_net(f'{R}/reg_std_ss_v800/best.pt')
Ep = link.layout.Ep
kk = torch.arange(N, device=dev); ll = torch.arange(M, device=dev)
DK = torch.minimum(kk, N - kk)[:, None]; DL = torch.minimum(ll, M - ll)[None, :]
BAND = {w: (DK <= w) | (DL <= w) for w in WS}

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

def levels(E2, w):
    """Per-frame, per-antenna two-level map from bin powers E2 [B,r,N,M] (w = None: one level)."""
    if w is None:
        return E2.mean((-1, -2), keepdim=True).expand_as(E2)
    B = BAND[w]; inb = (E2 * B).sum((-1, -2), keepdim=True) / B.sum(); outb = (E2 * ~B).sum((-1, -2), keepdim=True) / (~B).sum()
    return torch.where(B, inb, outb)

def errs(bh, d):
    return ((bh != d['bits'][:, 0]) & (~d['guard'])[None, :, :, None]).flatten(1).sum(1).cpu()

def boot_ratio(a, b, users=None, n=2000):
    g = torch.Generator().manual_seed(0); r = []
    u, inv = torch.unique(users, return_inverse=True); U = len(u)
    A = torch.zeros(U, dtype=torch.float64).index_add_(0, inv, a); B = torch.zeros(U, dtype=torch.float64).index_add_(0, inv, b)
    for _ in range(n):
        i = torch.randint(0, U, (U,), generator=g); r.append(A[i].sum() / B[i].sum())
    r = torch.tensor(r).double(); return [float(a.sum() / b.sum()), r.quantile(0.025).item(), r.quantile(0.975).item()]

def offline_spec(scen, snr, seed=77, nb=16):
    g = torch.Generator(device=dev); g.manual_seed(seed); sp = 0
    for _ in range(nb):
        d = scen.draw(64, g, snr=snr); A = anc(d['Hls'], d['snr_db']); sp = sp + spec(regress(rn, A, d['snr_db'], rsc) - d['H']) / nb
    return sp

def band_off(sp, w):
    B = BAND[w]; inb = (sp * B).sum((-1, -2), keepdim=True) / B.sum(); outb = (sp * ~B).sum((-1, -2), keepdim=True) / (~B).sum()
    return torch.where(B, inb, outb)

def run(scen, key, nb, snr, off, on_cfg):
    """off: name -> (V [r,t,N,M], lam) offline models; on_cfg: name -> (kind, w, lam) online models."""
    out = {}; users = []
    for b in range(nb):
        gg = torch.Generator(device=dev); gg.manual_seed(zlib.crc32(repr(key + (b,)).encode()) % (2**31))   # no SNR in the key
        d = scen.draw(64, gg, snr=snr); A = anc(d['Hls'], d['snr_db']); Hr = regress(rn, A, d['snr_db'], rsc)
        Z, h, K, noise = prep(d, Hr); nz = noise[:, None, None, None]; users.append(d['idx'].cpu())
        def add(k, bh): out.setdefault(k, []).append(errs(bh, d))
        for k, (V, lam) in off.items():
            q = nz if V is None else nz + lam * K * V[None, :, 0] + Ep * V[None].sum(2)
            add(k, equalise(Z, h, q, K, d['guard'])[0])
        bh0, s0 = equalise(Z, h, nz.expand_as(Z.real), K, d['guard'])
        E2 = (Z - h * torch.fft.fft2(s0)[:, None]).abs().pow(2)                                # pass-1 residual power
        Df = torch.fft.fft2(Hr - d['H']); Dt = torch.fft.fft2(d['X'])
        G2 = (Df[:, :, 0] * Dt[:, None, 0] + (Df[:, :, 1:] * Dt[:, None, 1:]).sum(2)).abs().pow(2) + nz  # genie disturbance power
        for k, (kind, w, lam) in on_cfg.items():
            src = G2 if kind == 'genie' else E2
            q = nz + lam * (levels(src, w) - nz).clamp_min(0) + 1e-12
            bh, s1 = equalise(Z, h, q, K, d['guard'])
            if kind == 'it2':
                E2b = (Z - h * torch.fft.fft2(s1)[:, None]).abs().pow(2)
                bh = equalise(Z, h, nz + lam * (levels(E2b, w) - nz).clamp_min(0) + 1e-12, K, d['guard'])[0]
            add(k, bh)
    nbits = int((~d['guard']).sum()) * 2
    return {k: torch.cat(v).double() for k, v in out.items()}, nbits, torch.cat(users).double()

res = {}
tr = Scenario(PathBank(P, TRAIN_CITIES, 'train', device=dev), link, (30.0, 500.0))
va = Scenario(PathBank(P, TRAIN_CITIES, 'val', device=dev), link, (30.0, 500.0))
scens = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link, (30.0, 500.0)),
         'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link, (30.0, 500.0))}
with torch.no_grad():
    for snr in (10.0, 15.0, 20.0):
        sp = offline_spec(tr, snr); flat = sp.mean((-1, -2), keepdim=True).expand_as(sp)
        offm = {'stat': sp, 'flat': flat}; offm.update({f'band{w}': band_off(sp, w) for w in (0, 1, 2)})
        onm = {'on_scalar': ('dd', None)}; onm.update({f'on_band{w}': ('dd', w) for w in WS})
        onm.update({f'it2_band{w}': ('it2', w) for w in WS}); onm.update({f'genie_band{w}': ('genie', w) for w in WS})
        onm['genie_scalar'] = ('genie', None)
        cv_off = {f'{m}_{l:g}': (V, l) for m, V in offm.items() for l in LAMS}
        cv_on = {f'{m}_{l:g}': (kind, w, l) for m, (kind, w) in onm.items() for l in LAMS_ON}
        ev, nb, _ = run(va, ('val', 'p4r5', snr), 8, snr, cv_off, cv_on)
        bv = {k: v.sum().item() / (len(v) * nb) for k, v in ev.items()}
        lam = {m: min(LAMS, key=lambda l: bv[f'{m}_{l:g}']) for m in offm}
        lam.update({m: min(LAMS_ON, key=lambda l: bv[f'{m}_{l:g}']) for m in onm})
        pick = lambda pre: min([m for m in onm if m.startswith(pre) and m[-1].isdigit()], key=lambda m: bv[f'{m}_{lam[m]:g}'])
        wb_off = min((0, 1, 2), key=lambda w: bv[f'band{w}_{lam[f"band{w}"]:g}'])
        sel = {'on_band': pick('on_band'), 'it2_band': pick('it2_band'), 'genie_band': pick('genie_band'), 'off_band': f'band{wb_off}'}
        off = {'noise_only': (None, 0.0), 'flat_1': (flat, 1.0), 'stat_1': (sp, 1.0)}
        off.update({f'{m}_tuned': (offm[m], lam[m]) for m in ('stat', 'flat', sel['off_band'])})
        on = {f'{m}_tuned': (onm[m][0], onm[m][1], lam[m]) for m in ('on_scalar', 'genie_scalar', sel['on_band'], sel['it2_band'], sel['genie_band'])}
        out = res.setdefault(f'snr{snr:g}', {'val_ber': bv, 'lam': lam, 'selected': sel})
        for spn, scen in scens.items():
            o2 = dict(off)
            if spn == 'unseen':                                        # oracle: spectrum re-measured with the unseen city's channels
                sps = offline_spec(scens['unseen'], snr, seed=78, nb=8); o2['site_stat_tuned'] = (sps, lam['stat'])
            e, nb, us = run(scen, (spn, 'p4r5'), NB_TEST, snr, o2, on)
            ref = ['flat_tuned', 'on_scalar_tuned', 'stat_tuned']
            pairs = [(k, r) for r in ref for k in e if k != r]
            out[spn] = {'ber': {k: v.sum().item() / (len(v) * nb) for k, v in e.items()}, 'errors': {k: int(v.sum().item()) for k, v in e.items()},
                        'frames': len(e['flat_1']), 'users': int(torch.unique(us).numel()),
                        'ratio_ci_user': {f'{a}/{b}': boot_ratio(e[a], e[b], us) for a, b in pairs}}
            print(f'snr{snr:g}', spn, 'sel', sel, {k: f'{v:.2e}' for k, v in out[spn]['ber'].items()}, flush=True)
            print('   ', {k: [round(x, 3) for x in v] for k, v in out[spn]['ratio_ci_user'].items() if k.endswith('/flat_tuned') or k.endswith('/on_scalar_tuned')}, flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)
