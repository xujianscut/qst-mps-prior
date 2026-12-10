"""evaluate the new SamplerV2 hardware data (data/hw_n{n}_M30_S1000.npz) with the S=200 networks
and the validation-chosen hyperparameters and gate thresholds of big_n{n}_chi2_shallow_S200.json.
Records: pooled design means from the first S shots of each setting (S=200, matching training) and from all 1000.
Fidelity is to the ideal circuit output (exact chi=2 MPS from the stored angles).
Also: the gate statistic on the five earlier EstimatorV2 records (hw_local.npz, 4096 shots)."""
import json, os, sys, numpy as np, torch
from mps_native import MPSSys
from common import OUT, CondDrop, onehot
dev = torch.device('cuda:0'); torch.manual_seed(0)
R = RB = OUT + '/'; HW = os.environ.get('QST_HW_DIR', 'data') + '/'
NS = [int(x) for x in sys.argv[1].split(',')]
out = {}


def pooled(bits, settings, DES, S):
    """bits (M,9,shots,n) uint8 -> (M,k) pooled parity means over covering settings, first S shots."""
    b = torch.tensor(bits[:, :, :S].astype(np.int64), device=dev)
    M_, _, _, n = b.shape; o = torch.zeros(M_, len(DES), device=dev)
    for j, v in enumerate(DES):
        acc = []
        for s in range(9):
            if all(v[q] == 0 or v[q] == settings[s][q] for q in range(n)):
                qs = [q for q in range(n) if v[q]]
                acc.append((1 - 2 * (b[:, s][:, :, qs].sum(-1) % 2)).float().mean(1))
        o[:, j] = torch.stack(acc).mean(0)
    return o


for n in NS:
    d = np.load(HW + f'hw_n{n}_M30_S1000.npz'); Mx = MPSSys(n, dev, chi=2, shots=200)
    DES = Mx.design('local'); OPS = Mx.ops(DES); OHOT = onehot(DES, dev)
    th1 = torch.tensor(d['th1'], dtype=torch.float32, device=dev); th2 = torch.tensor(d['th2'], dtype=torch.float32, device=dev)
    truth = Mx.pad_to_shapes(Mx.circuit([th1, th2], 1, 2))
    meta = json.load(open(R + f'big_n{n}_chi2_shallow_S200.json')); sel = meta['sel']; cls = meta['best_classical']; tau = meta['tau']
    ck = RB + f'ckpt_n{n}_local_S200_s30000.pt' if n <= 10 else R + f'ckpt_big_n{n}_chi2_shallow_S200.pt'
    net = CondDrop(4 * n, Mx.THETA).to(dev); net.load_state_dict(torch.load(ck, map_location=dev)); net.eval()
    ideal = Mx.expect_cs(truth, OPS)

    def fit(o, init, iters, kind, lam=0.0, ref=None, lr=0.05, S=200):
        th = init.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=lr); refc = Mx.split_cores(ref) if ref is not None else None
        for _ in range(iters):
            cs = Mx.split_cores(th); e = Mx.expect_cs(cs, OPS)
            if kind == 'ls': l = ((e - o) ** 2).mean(1)
            elif kind == 'wls': l = ((e - o) ** 2 / (1 - o ** 2).clamp_min(1.0 / S)).mean(1)
            else:
                v = (1 - e ** 2).clamp_min(1.0 / S); l = ((e - o) ** 2 / v + torch.log(v) / S).mean(1)
            if lam > 0: l = l + lam * (1 - Mx.fid_cs(cs, refc))
            opt.zero_grad(); l.mean().backward(); opt.step()
        return th.detach()

    res_n = {}
    for S in [200, 1000]:
        o = pooled(d['bits'], d['settings'], DES, S)
        with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(o.shape[0], -1, -1), o)
        fl, fc = [], []
        for r in range(5):  # average over five random initializations (30 states)
            init = 0.1 * torch.randn(o.shape[0], Mx.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(r))
            tl = fit(o, init, sel['ls'][1], 'ls', S=S)
            if cls.endswith('2'):
                tc = fit(o, fit(o, init, 100, 'ls', S=S), sel[cls][1], cls[:-1], lr=0.01, S=S)
            else: tc = fit(o, init, sel[cls][1], cls, S=S)
            fl.append(Mx.fid_cs(truth, Mx.split_cores(tl))); fc.append(Mx.fid_cs(truth, Mx.split_cores(tc)))
        fl = torch.stack(fl).mean(0); fc = torch.stack(fc).mean(0)
        lam = float(sel['map'][0][3:]); tm = fit(o, thn, sel['map'][1], 'ls', lam, thn, S=S)
        fn = Mx.fid_cs(truth, Mx.split_cores(thn)); fm = Mx.fid_cs(truth, Mx.split_cores(tm))
        en = Mx.expect(thn, OPS); r_ = (((en - o) ** 2) / ((1 - o ** 2).clamp_min(1.0 / S) / S)).mean(1)
        g = r_ > tau; fg = torch.where(g, fc, fm); dd = fm - fc
        row = dict(hw_minus_ideal=(o - ideal).abs().mean().item(), net=fn.mean().item(), ls=fl.mean().item(), cls=fc.mean().item(), cls_name=cls,
                   map=fm.mean().item(), gated=fg.mean().item(), routed=g.float().mean().item(), map_minus_cls=dd.mean().item(),
                   se=(dd.std() / np.sqrt(len(dd))).item(), map_wins=(dd > 0).float().mean().item(), r_median=r_.median().item(), tau=tau)
        res_n[f'S{S}'] = row
        print(f"[hw n={n} S={S}] |hw-ideal| {row['hw_minus_ideal']:.4f} | net {row['net']:.4f} ls {row['ls']:.4f} {cls} {row['cls']:.4f} "
              f"map {row['map']:.4f} gated {row['gated']:.4f} | map-{cls} {row['map_minus_cls']:+.4f}({row['se']:.4f}) wins {row['map_wins']*100:.0f}% "
              f"| routed {row['routed']*100:.0f}% (median r {row['r_median']:.2f}, tau {tau:.2f})", flush=True)
    out[n] = res_n

# gate on the earlier EstimatorV2 records (n=6, 4096 shots)
if os.path.exists(HW + 'hw_local.npz') and 6 in NS:
    from common import Sys
    S6 = Sys(6, dev, shots=200); DES6 = S6.design('local'); TAB6 = S6.pauli_tables(DES6); OH6 = onehot(DES6, dev)
    d = np.load(HW + 'hw_local.npz', allow_pickle=True)
    e_hw = torch.tensor(d['exp_hw'], dtype=torch.float32, device=dev)
    net = CondDrop(24, S6.THETA).to(dev); net.load_state_dict(torch.load(RB + 'ckpt_n6_local_S200_s30000.pt', map_location=dev)); net.eval()
    with torch.no_grad(): en = S6.expect(S6.th_to_state(net(OH6.unsqueeze(0).expand(5, -1, -1), e_hw)), TAB6)
    tau6 = json.load(open(R + 'big_n6_chi2_shallow_S200.json'))['tau']
    old = {}
    for S in [200, 4096]:
        r_ = (((en - e_hw) ** 2) / ((1 - e_hw ** 2).clamp_min(1.0 / S) / S)).mean(1)
        old[f'S{S}'] = dict(r=r_.tolist(), routed=(r_ > tau6).float().mean().item(), tau=tau6)
        print(f"[old hw, 4096 shots, gate normalized at S={S}] r {np.round(r_.cpu().numpy(), 2)} tau {tau6:.2f}", flush=True)
    out['old_estimator'] = old
json.dump(out, open(R + 'hweval.json', 'w'), indent=1); print('[dumped]')
