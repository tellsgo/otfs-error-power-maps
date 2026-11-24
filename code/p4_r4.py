"""P4 round-4 rebuttal: as p4_r3.py, with the lambda grid extended to 128 for every model, every model tuned on the
same validation frames (spectrum, scalar, ten random permutations, two cyclic shifts, a two-level band model, receive
covariance, pilot scaling), absolute errors and user-cluster bootstrap intervals, and the window intervention repeated
on the regression estimators reg_std_ss_v800 / reg_w14_ss_v800.
Round 3 notes: (regression estimate, single stream, test speeds up to 500 km/h).
(1) Weight of the error term: q_r[f; lam] = MN sigma^2 + lam K V_r1[f] + Ep sum_t V_rt[f] for the error spectrum and for the
    scalar model; lam is chosen on validation users (512 frames), then frozen for the test users (512 frames, the frames of
    the main table).  Per-frame bit errors are kept for paired bootstrap intervals of BER ratios.
(2) Intervention on the origin of the bands: error spectrum of the LMMSE anchor with the k_max = 7 window and with a
    k_max = 14 window inside the same guard (layout w14), 20 dB, training frames."""
import os
import json, math, zlib, torch
from otfs5.anchor import AnchorBank
from otfs5.diffusion import regress
from otfs5.evaluate import load_net
from otfs5.layouts import get_layout
from otfs5.sim import TRAIN_CITIES, UNSEEN_CITIES, Link, PathBank, Scenario
from otfs5.uncertainty import spec
dev = os.environ.get('OTFS_DEV', 'cuda'); R = '__OTFS_ROOT__/runs_v22'; P = '__OTFS_ROOT__/paths'; N, M = 64, 128
LAMS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
import sys
NB_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 32          # batches of 64 test frames
OUT = sys.argv[2] if len(sys.argv) > 2 else '__OTFS_ROOT__/results/v22/p4_r4.json'
link = Link(layout=get_layout('std'), data_tx=(0,)); anc = AnchorBank(link, 'std', speed_range=(30.0, 800.0))
rn, rsc, _ = load_net(f'{R}/reg_std_ss_v800/best.pt')
Ep = link.layout.Ep; wmask = link.window_mask(dev)[None, None]

def frame_errors(d, Hh, V, lam, Cf=None, Cfull=None):
    """Per-frame bit errors of the single stream with q = noise + lam K V_r0 + Ep sum_t V_rt (diagonal), or the full Rx covariance."""
    P_ = torch.zeros_like(d['X']); amp = math.sqrt(Ep)
    for u in range(link.nt):
        P_[:, u, link.layout.kp % N, (link.layout.lp + u * link.layout.dl) % M] = amp
    Hf = torch.fft.fft2(Hh); Z = torch.fft.fft2(d['Y']) - torch.einsum('brtkl,btkl->brkl', Hf, torch.fft.fft2(P_))
    K = float((~d['guard']).sum()); noise = (10.0 ** (-d['snr_db'] / 10.0) * N * M)
    h = Hf[:, :, 0]
    if Cf is None:
        Vb = None if V is None else (V[None] if V.dim() == 4 else V)          # [B or 1, r, t, N, M]
        q = noise[:, None, None, None] + (0 if V is None else lam * K * Vb[:, :, 0] + Ep * Vb.sum(2))
        xf = (h.conj() * Z / q).sum(1) / ((h.abs().pow(2) / q).sum(1) + 1.0 / K)
    else:
        nr = h.shape[1]; Zr = Z.permute(0, 2, 3, 1)[..., None]; hr = h.permute(0, 2, 3, 1)[..., None]
        if Cfull is None:
            pil = torch.diag_embed((Ep * V.sum(1)).permute(1, 2, 0)).to(Z.dtype)
        else:                                  # sum_{t,u} P_t P_u^* C_tu with the known pilot spectra
            Pf = torch.fft.fft2(P_[0])                                            # [t,N,M]
            pil = torch.einsum('tkl,ukl,kltu rs->klrs'.replace(' ', ''), Pf, Pf.conj(), Cfull)
        Q = noise[:, None, None, None, None] * torch.eye(nr, device=dev, dtype=Z.dtype) + lam * K * Cf[None] + pil[None]
        Qh = torch.linalg.solve(Q, hr)
        xf = (Qh.conj().transpose(-1, -2) @ Zr)[..., 0, 0] / ((hr.conj().transpose(-1, -2) @ Qh)[..., 0, 0].real + 1.0 / K)
    xh = torch.fft.ifft2(xf); bh = torch.stack([(xh.real < 0), (xh.imag < 0)], -1).long()
    return ((bh != d['bits'][:, 0]) & (~d['guard'])[None, :, :, None]).flatten(1).sum(1).cpu(), int((~d['guard']).sum()) * 2

def boot_ratio(a, b, users=None, n=2000):
    """Ratio of error sums with a 95% bootstrap interval; with users, whole users are resampled (cluster bootstrap)."""
    g = torch.Generator().manual_seed(0); r = []
    if users is None:
        F = len(a)
        for _ in range(n):
            i = torch.randint(0, F, (F,), generator=g); r.append(a[i].sum() / b[i].sum())
    else:
        u, inv = torch.unique(users, return_inverse=True); U = len(u)
        A = torch.zeros(U, dtype=torch.float64).index_add_(0, inv, a); B = torch.zeros(U, dtype=torch.float64).index_add_(0, inv, b)
        for _ in range(n):
            i = torch.randint(0, U, (U,), generator=g); r.append(A[i].sum() / B[i].sum())
    r = torch.tensor(r).double(); return [float(a.sum() / b.sum()), r.quantile(0.025).item(), r.quantile(0.975).item()]

res = {}; users_l = []
tr = Scenario(PathBank(P, TRAIN_CITIES, 'train', device=dev), link, (30.0, 500.0))
va = Scenario(PathBank(P, TRAIN_CITIES, 'val', device=dev), link, (30.0, 500.0))
scens = {'test': Scenario(PathBank(P, TRAIN_CITIES, 'test', device=dev), link, (30.0, 500.0)),
         'unseen': Scenario(PathBank(P, UNSEEN_CITIES, 'all', device=dev), link, (30.0, 500.0))}
with torch.no_grad():
    for snr in (15.0, 20.0):
        g = torch.Generator(device=dev); g.manual_seed(77); sp = 0; Cf = 0; Cfull = 0; pres = 0.0; rho_l, mse_l = [], []
        for _ in range(16):
            d = tr.draw(64, g, snr=snr); A = anc(d['Hls'], d['snr_db']); Hr = regress(rn, A, d['snr_db'], rsc)
            sp = sp + spec(Hr - d['H']) / 16
            Da = torch.fft.fft2(Hr - d['H']); Df = Da[:, :, 0]; Cf = Cf + torch.einsum('brkl,bskl->klrs', Df, Df.conj()) / (64 * 16)
            Cfull = Cfull + torch.einsum('brtkl,bsukl->kltrus', Da, Da.conj()).permute(0, 1, 2, 4, 3, 5) / (64 * 16)   # [k,l,t,u,r,s]
            pres += ((d['Hls'] - Hr) * wmask).abs().pow(2).flatten(1).sum(1).mean().item() / 16
        flat = sp.mean((-1, -2), keepdim=True).expand_as(sp)
        gp = torch.Generator(device=dev); gp.manual_seed(5); perm = torch.randperm(N * M, generator=gp, device=dev)
        perm_sp = sp.flatten(-2)[..., perm].view_as(sp)             # same values, random locations
        perms = []
        for ps in range(10):                                        # ten independent permutations, one map for all (r, t)
            gq = torch.Generator(device=dev); gq.manual_seed(100 + ps); pq = torch.randperm(N * M, generator=gq, device=dev)
            perms.append(sp.flatten(-2)[..., pq].view_as(sp))
        shifts = {'shiftH': torch.roll(sp, (N // 2, M // 2), (-2, -1)), 'shiftQ': torch.roll(sp, (N // 4, M // 4), (-2, -1))}
        def band(w):                                                # two levels: zero-frequency row and column +- w, rest
            kk = torch.arange(N, device=dev); ll = torch.arange(M, device=dev)
            dk = torch.minimum(kk, N - kk)[:, None]; dl_ = torch.minimum(ll, M - ll)[None, :]
            B = (dk <= w) | (dl_ <= w)
            inb = (sp * B).sum((-1, -2), keepdim=True) / B.sum(); outb = (sp * ~B).sum((-1, -2), keepdim=True) / (~B).sum()
            return torch.where(B, inb, outb)
        bands = {f'band{w}': band(w) for w in (0, 1, 2)}
        def run(scen, seedkey, nb, cfgs):
            out = {k: [] for k in cfgs}; nbits = None
            for b in range(nb):
                gg = torch.Generator(device=dev); gg.manual_seed(zlib.crc32(repr(seedkey + (snr, b)).encode()) % (2**31))
                d = scen.draw(64, gg, snr=snr); A = anc(d['Hls'], d['snr_db']); Hr = regress(rn, A, d['snr_db'], rsc)
                fp = ((d['Hls'] - Hr) * wmask).abs().pow(2).flatten(1).sum(1)[:, None, None, None, None] / pres
                if seedkey[0] == 'test':
                    rho_l.append(fp.flatten().cpu()); mse_l.append((Hr - d['H']).abs().pow(2).flatten(1).sum(1).cpu())
                if seedkey[0] != 'val':
                    users_l.append(d['idx'].cpu())
                gr = torch.Generator(device=dev); gr.manual_seed(b); fr = fp[torch.randperm(64, generator=gr, device=dev)]   # random scaling, same spread
                for k, (V, lam, kind) in cfgs.items():
                    Vk = V[None] * fp if kind == 'pilot' else (V[None] * fr if kind == 'random' else V)
                    e, nbits = frame_errors(d, Hr, Vk, lam, Cf if kind in ('cov', 'covfull') else None, Cfull if kind == 'covfull' else None)
                    out[k].append(e)
                nbits = int((~d['guard']).sum()) * 2
            return {k: torch.cat(v).double() for k, v in out.items()}, nbits
        models = {'stat': (sp, 'diag'), 'flat': (flat, 'diag'), 'cov': (sp, 'cov'), 'pilot': (sp, 'pilot')}
        models.update({f'perm{i}': (v, 'diag') for i, v in enumerate(perms)}); models.update({k: (v, 'diag') for k, v in shifts.items()})
        models.update({k: (v, 'diag') for k, v in bands.items()})
        cfg_val = {f'{m}_{l:g}': (V, l, kind) for m, (V, kind) in models.items() for l in LAMS}
        ev, nb = run(va, ('val',), 8, cfg_val)
        ber_val = {k: v.sum().item() / (len(v) * nb) for k, v in ev.items()}
        lam = {m: min(LAMS, key=lambda l: ber_val[f'{m}_{l:g}']) for m in models}
        wb = min((0, 1, 2), key=lambda w: ber_val[f'band{w}_{lam[f"band{w}"]:g}'])
        cfg = {'mismatched': (None, 0.0, 'diag'), 'flat_1': (flat, 1.0, 'diag'), 'stat_1': (sp, 1.0, 'diag')}
        cfg.update({f'{m}_tuned': (V, lam[m], kind) for m, (V, kind) in models.items() if not m.startswith('band') or m == f'band{wb}'})
        out = res.setdefault(f'snr{snr:g}', {'val_ber': ber_val, 'lam': lam, 'band_w': wb})
        for spn, scen in scens.items():
            e, nb = run(scen, (spn, 'p4r3'), NB_TEST, cfg)
            us = torch.cat(users_l).double(); users_l.clear()
            pairs = [(k, 'flat_tuned') for k in e if k.endswith('_tuned') and k != 'flat_tuned'] + [('cov_tuned', 'stat_tuned'), ('pilot_tuned', 'stat_tuned'), ('stat_1', 'flat_1')]
            out[spn] = {'ber': {k: v.sum().item() / (len(v) * nb) for k, v in e.items()}, 'errors': {k: int(v.sum().item()) for k, v in e.items()},
                        'frames': len(e['flat_1']), 'users': int(torch.unique(us).numel()),
                        'ratio_ci': {f'{a}/{b}': boot_ratio(e[a], e[b]) for a, b in pairs},
                        'ratio_ci_user': {f'{a}/{b}': boot_ratio(e[a], e[b], us) for a, b in pairs}}
            print(f'snr{snr:g}', spn, 'lam', lam, {k: f'{v:.2e}' for k, v in out[spn]['ber'].items()}, flush=True)
            print('   ', {k: [round(x, 3) for x in v] for k, v in out[spn]['ratio_ci_user'].items()}, flush=True)
        rr, mm = torch.cat(rho_l), torch.cat(mse_l); rk = lambda x: x.argsort().argsort().double()
        out['spearman_rho_mse'] = torch.corrcoef(torch.stack([rk(rr), rk(mm)]))[0, 1].item(); rho_l.clear(); mse_l.clear()
        print('spearman rho vs per-frame error', out['spearman_rho_mse'], flush=True)
    # (2) window intervention on the LMMSE anchor
    out = res.setdefault('window', {})
    for lay, net in (('std', None), ('w14', None), ('std', 'reg_std_ss_v800'), ('w14', 'reg_w14_ss_v800')):
        lk = Link(layout=get_layout(lay), data_tx=(0,)); an = AnchorBank(lk, lay, speed_range=(30.0, 800.0))
        nn = load_net(f'{R}/{net}/best.pt') if net else None
        sc = Scenario(PathBank(P, TRAIN_CITIES, 'train', device=dev), lk, (30.0, 500.0))
        g = torch.Generator(device=dev); g.manual_seed(77); s_ = 0
        for _ in range(16):
            d = sc.draw(64, g, snr=20.0); Ah = an(d['Hls'], d['snr_db'])
            Eh = (regress(nn[0], Ah, d['snr_db'], nn[1]) if nn else Ah) - d['H']; s_ = s_ + spec(Eh) / 16
        m = s_.mean((0, 1)); tot = m.sum().item()
        rowcol = (m[0, :].sum() + m[:, 0].sum() - m[0, 0]).item() / tot
        q = torch.quantile(10 * torch.log10(m.flatten()), torch.tensor([0.01, 0.99], device=dev))
        key = f'{lay}_{net or "lmmse"}'; out[key] = dict(rowcol_share=rowcol, range_1_99_db=(q[1] - q[0]).item(), total=tot)
        print('window', key, out[key], flush=True)
json.dump(res, open(OUT, 'w'), indent=1)
