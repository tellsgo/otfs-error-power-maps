"""P4 round 7 (from p4_r6.py): the per-bin moving average of the decision residual over widths 3, 5, 9 and 17 with lambda up to 8,
its genie-data version, against the band and scalar models.  Round 6 header follows.
P4 round 6: mechanism and reach of the label-free online band model (p4_r5.py), on the same paired frames.
(1) Decision contamination: first-pass BER and frame error rate, and the band model built from the residual with the true
    data (E = Z - h D, the realised disturbance) instead of the decisions ('gd', genie data).
(2) Calibration: per frame and receive antenna, the two decision-directed band levels against the genie-data levels
    (mean and spread of their ratio in dB, correlation of the log levels).
(3) Generic baselines with the same two passes: decision-directed subband levels on a regular grid of 4x4 and 8x8 tiles of
    the 2D-DFT plane, and a per-bin 5x5 moving average of the residual power.
(4) Other estimators: the LMMSE anchor and the one-step diffusion estimate, with their own offline spectra.
(5) The offline spectrum with lambda = 1 on the same frames.
All widths and weights chosen on validation users of the training cities and frozen.
  python p4_r6.py [NB_TEST] [OUT]"""
import os
import json, math, sys, zlib, torch
import torch.nn.functional as F
from otfs5.anchor import AnchorBank
from otfs5.diffusion import alphas_for, ddim_sample, regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario
from otfs5.uncertainty import spec
dev = os.environ.get('OTFS_DEV', 'cuda'); R = '__OTFS_ROOT__/runs_v22'; P = '__OTFS_ROOT__/paths'; N, M = 64, 128
LAMS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
LAMS_ON = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
WS = (0, 1, 2, 4)
NB_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 32
OUT = sys.argv[2] if len(sys.argv) > 2 else '__OTFS_ROOT__/results/v22/p4_r7.json'
link = Link(layout=get_layout('std'), data_tx=(0,)); anc = AnchorBank(link, 'std', speed_range=(30.0, 800.0), snrs=(15.0, 20.0))
rn, rsc, _ = load_net(f'{R}/reg_std_ss_v800/best.pt')
dn, dsc, dcfg = load_net(f'{R}/diffA_std_ss_v800/best.pt'); ab = alphas_for(dcfg.get('schedule', 'cosine')).to(dev)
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

ONLINE = {'on_scalar': ('scalar', None)}
ONLINE.update({f'on_band{w}': ('band', w) for w in WS}); ONLINE.update({f'gd_band{w}': ('band', w) for w in WS})
ONLINE.update({f'on_smooth{w}': ('smooth', w) for w in (3, 5, 9, 17)}); ONLINE.update({f'gd_smooth{w}': ('smooth', w) for w in (3, 5, 9, 17)})

def run(scen, key, nb, snr, est, off, on_cfg, calib_w=None):
    out = {}; users = []; fp_err = []; fp_frame = []; cal = []
    for b in range(nb):
        gg = torch.Generator(device=dev); gg.manual_seed(zlib.crc32(repr(key + (b,)).encode()) % (2**31))
        d = scen.draw(64, gg, snr=snr); Hh = estimate(est, d, b)
        Z, h, K, noise = prep(d, Hh); nz = noise[:, None, None, None]; users.append(d['idx'].cpu())
        def add(k, bh): out.setdefault(k, []).append(errs(bh, d))
        for k, (V, lam) in off.items():
            q = nz if V is None else nz + lam * K * V[None, :, 0] + Ep * V[None].sum(2)
            add(k, equalise(Z, h, q, K, d['guard'])[0])
        bh0, s0 = equalise(Z, h, nz.expand_as(Z.real), K, d['guard'])
        e0 = errs(bh0, d); fp_err.append(e0); fp_frame.append((e0 > 0).float())
        E2 = (Z - h * torch.fft.fft2(s0)[:, None]).abs().pow(2)                              # decision residual
        Dtrue = torch.fft.fft2(d['X'][:, 0] * (~d['guard'])[None])                             # true data part of antenna 1
        G2 = (Z - h * Dtrue[:, None]).abs().pow(2)                                             # realised disturbance
        if calib_w is not None:
            B = BAND[calib_w]
            lv = lambda X: torch.stack([(X * B).sum((-1, -2)) / B.sum(), (X * ~B).sum((-1, -2)) / (~B).sum()], -1)   # [B, r, 2]
            cal.append(torch.stack([lv(E2), lv(G2)], -1).cpu())
        for k, (kind, w, lam) in on_cfg.items():
            src = G2 if k.startswith('gd_') else E2
            q = nz + lam * (levels(src, kind, w) - nz).clamp_min(0) + 1e-12
            add(k, equalise(Z, h, q, K, d['guard'])[0])
    nbits = int((~d['guard']).sum()) * 2
    res = {k: torch.cat(v).double() for k, v in out.items()}
    extra = dict(first_pass_ber=torch.cat(fp_err).sum().item() / (len(torch.cat(fp_err)) * nbits), first_pass_fer=torch.cat(fp_frame).mean().item())
    if cal:
        c = torch.cat(cal).double(); r = 10 * torch.log10(c[..., 0] / c[..., 1])                 # [F, r, 2 levels], dd over gd in dB
        lg = torch.log10(c)
        extra['calib'] = {lvl: dict(mean_db=r[..., i].mean().item(), sd_db=r[..., i].std().item(),
                                    p05_db=r[..., i].flatten().quantile(0.05).item(), p95_db=r[..., i].flatten().quantile(0.95).item(),
                                    corr_log=torch.corrcoef(torch.stack([lg[..., i, 0].flatten(), lg[..., i, 1].flatten()]))[0, 1].item())
                          for i, lvl in enumerate(('band', 'rest'))}
        extra['calib']['contrast_db'] = dict(dd=(10 * torch.log10(c[..., 0, 0] / c[..., 1, 0])).mean().item(), gd=(10 * torch.log10(c[..., 0, 1] / c[..., 1, 1])).mean().item())
    return res, nbits, torch.cat(users).double(), extra

res = {}
tr = Scenario(PathBank(P, TRAIN_CITIES, 'train', device=dev), link, (30.0, 500.0))
va = Scenario(PathBank(P, TRAIN_CITIES, 'val', device=dev), link, (30.0, 500.0))
scens = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link, (30.0, 500.0)),
         'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link, (30.0, 500.0))}
with torch.no_grad():
    for est in ('reg', 'lmmse', 'diff'):
        for snr in (15.0, 20.0):
            sp = offline_spec(tr, snr, est); flat = sp.mean((-1, -2), keepdim=True).expand_as(sp)
            offm = {'stat': sp, 'flat': flat}
            cv_off = {f'{m}_{l:g}': (V, l) for m, V in offm.items() for l in LAMS}
            cv_on = {f'{m}_{l:g}': (kind, w, l) for m, (kind, w) in ONLINE.items() for l in LAMS_ON}
            ev, nb, _, _ = run(va, ('val', 'p4r5', snr), 8, snr, est, cv_off, cv_on)
            bv = {k: v.sum().item() / (len(v) * nb) for k, v in ev.items()}
            lam = {m: min(LAMS, key=lambda l: bv[f'{m}_{l:g}']) for m in offm}
            lam.update({m: min(LAMS_ON, key=lambda l: bv[f'{m}_{l:g}']) for m in ONLINE})
            wsel = {pre: min([m for m in ONLINE if m.startswith(pre)], key=lambda m: bv[f'{m}_{lam[m]:g}']) for pre in ('on_band', 'gd_band', 'on_smooth', 'gd_smooth')}
            off = {'noise_only': (None, 0.0), 'flat_1': (flat, 1.0), 'stat_1': (sp, 1.0), 'flat_tuned': (flat, lam['flat']), 'stat_tuned': (sp, lam['stat'])}
            sel = ['on_scalar', wsel['on_band'], wsel['gd_band'], wsel['on_smooth'], wsel['gd_smooth']] + [m for m in ('on_smooth3', 'on_smooth5', 'on_smooth9', 'on_smooth17') if m != wsel['on_smooth']]
            on = {f'{m}_tuned': (ONLINE[m][0], ONLINE[m][1], lam[m]) for m in sel}
            out = res.setdefault(est, {}).setdefault(f'snr{snr:g}', {'lam': lam, 'selected': wsel})
            for spn, scen in scens.items():
                e, nb, us, extra = run(scen, (spn, 'p4r5'), NB_TEST if est == 'reg' else NB_TEST // 2, snr, est, off, on,
                                       calib_w=ONLINE[wsel['on_band']][1])
                ob = wsel['on_band'] + '_tuned'
                pairs = [(k, 'flat_tuned') for k in e if k != 'flat_tuned'] + [(k, 'on_scalar_tuned') for k in e if k.startswith(('on_', 'gd_')) and k != 'on_scalar_tuned'] + [(ob, wsel['gd_band'] + '_tuned'), (wsel['on_smooth'] + '_tuned', wsel['gd_smooth'] + '_tuned'), (wsel['on_smooth'] + '_tuned', ob)]
                out[spn] = {'ber': {k: v.sum().item() / (len(v) * nb) for k, v in e.items()}, 'errors': {k: int(v.sum().item()) for k, v in e.items()},
                            'frames': len(e['flat_1']), 'users': int(torch.unique(us).numel()), **extra,
                            'ratio_ci_user': {f'{a}/{b}': boot_ratio(e[a], e[b], us) for a, b in pairs}}
                print(est, f'snr{snr:g}', spn, 'sel', wsel, {k: f'{v:.2e}' for k, v in out[spn]['ber'].items()}, 'fp', round(extra['first_pass_ber'], 5), round(extra['first_pass_fer'], 3), flush=True)
                print('   ', {k: [round(x, 3) for x in v] for k, v in out[spn]['ratio_ci_user'].items()}, flush=True)
                print('    calib', extra.get('calib'), flush=True)
            json.dump(res, open(OUT, 'w'), indent=1)
