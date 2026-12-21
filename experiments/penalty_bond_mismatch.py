"""Fidelity penalty vs Euclidean core penalty when prior and fit do not share coordinates (section 7.7).
The network outputs bond-dimension-2 cores; the refinement fits bond dimension chi_fit (4) cores. The prior state is
the network's estimate. Fidelity penalty: lam (1 - F(psi_theta, psi_hat)). Euclidean penalty: lam ||theta - pad(theta_hat)||^2 / d,
where pad embeds the chi=2 cores into chi_fit cores with zeros (the natural embedding). Both start at
pad(theta_hat) + 0.01 noise (exact zero padding is a stationary point for the new bond directions).
Also reported: LS at chi_fit from random init, LS and MAP at chi=2 (stored selections). lam, T chosen on validation."""
import argparse, json, os, numpy as np, torch
from mps_native import MPSSys
from common import OUT, CondDrop, onehot
ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=10); ap.add_argument('--shots', type=int, default=200); ap.add_argument('--chifit', type=int, default=4)
args = ap.parse_args()
dev = torch.device('cuda:0'); torch.manual_seed(0)
n, Sh = args.n, args.shots
R = RB = OUT + '/'
tag = f"big_n{n}_chi2_shallow_S{Sh}"
M2 = MPSSys(n, dev, chi=2, shots=Sh); M4 = MPSSys(n, dev, chi=args.chifit, shots=Sh)
DES = M2.design('local'); OPS = M2.ops(DES); OHOT = onehot(DES, dev)
meta = json.load(open(R + tag + '.json')); sel = meta['sel']
old = RB + f"ckpt_n{n}_local_S{Sh}_s30000.pt"
ck = old if (n <= 10 and os.path.exists(old)) else R + f"ckpt_{tag}.pt"
net = CondDrop(4 * n, M2.THETA).to(dev); net.load_state_dict(torch.load(ck, map_location=dev)); net.eval()


def make_set(seed, nseed):
    cs = M2.split_cores(M2.family('shallow', 200, seed=seed, spread=0.6)); te = M2.expect_cs(cs, OPS)
    g = torch.Generator(device=dev).manual_seed(nseed)
    return cs, te + torch.sqrt(((1 - te ** 2).clamp_min(0)) / Sh) * torch.randn(te.shape, device=dev, generator=g)


def pad(th2): return M4.cores_to_th(M4.pad_to_shapes(M2.split_cores(th2)))


def fit(Mx, o, init, iters, pen=None, lam=0.0, ref=None, ckp=(), lr=0.05):
    th = init.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=lr); rec = {}
    refc = Mx.split_cores(ref) if ref is not None else None
    for it in range(1, iters + 1):
        cs = Mx.split_cores(th); loss = ((Mx.expect_cs(cs, OPS) - o) ** 2).mean(1)
        if pen == 'fid': loss = loss + lam * (1 - Mx.fid_cs(cs, refc))
        elif pen == 'euc': loss = loss + lam * ((th - ref) ** 2).mean(1)
        opt.zero_grad(); loss.mean().backward(); opt.step()
        if it in ckp: rec[it] = th.detach().clone()
    return th.detach(), rec


TS = [10, 25, 50, 100, 200, 500]
LF = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]; LE = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def runs(o):
    with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(o.shape[0], -1, -1), o)
    ref = pad(thn); init = ref + 0.01 * torch.randn(ref.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
    out = {}
    for pen, grid in [('fid', LF), ('euc', LE)]:
        for lam in grid:
            for T, th in fit(M4, o, init, max(TS), pen, lam, ref, ckp=TS)[1].items(): out[(pen, lam, T)] = th
    r0 = 0.1 * torch.randn(o.shape[0], M4.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
    for T, th in fit(M4, o, r0, 2000, ckp=TS + [1000, 2000])[1].items(): out[('ls4', 0, T)] = th
    for T, th in fit(M4, o, init, max(TS), ckp=TS)[1].items(): out[('warm4', 0, T)] = th
    return out, thn


csv, ov = make_set(555, 5555); EV, _ = runs(ov)
Fv = {k: M4.fid_cs(M4.pad_to_shapes(csv), M4.split_cores(v)).mean().item() for k, v in EV.items()}
best = {}
for k, v in Fv.items():
    if k[0] not in best or v > Fv[best[k[0]]]: best[k[0]] = k
print('[val] ' + ' | '.join(f"{g}: {b} {Fv[b]:.4f}" for g, b in best.items()), flush=True)

cst, ot = make_set(999, 4242); ET, thn = runs(ot); cst4 = M4.pad_to_shapes(cst)
F = {g: M4.fid_cs(cst4, M4.split_cores(ET[b])) for g, b in best.items()}
init2 = 0.1 * torch.randn(200, M2.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
F['ls2'] = M2.fid_cs(cst, M2.split_cores(fit(M2, ot, init2, sel['ls'][1])[0]))
F['map2'] = M2.fid_cs(cst, M2.split_cores(fit(M2, ot, thn, sel['map'][1], 'fid', float(sel['map'][0][3:]), thn)[0]))
F['net'] = M2.fid_cs(cst, M2.split_cores(thn))


def stat(d): return dict(mean=d.mean().item(), se=(d.std() / np.sqrt(len(d))).item(), wins=(d > 0).float().mean().item())


res = dict(n=n, S=Sh, chifit=args.chifit, sel={g: list(map(str, b)) for g, b in best.items()}, fid={k: v.mean().item() for k, v in F.items()},
           fid_minus_euc=stat(F['fid'] - F['euc']), fid_minus_ls4=stat(F['fid'] - F['ls4']), euc_minus_ls4=stat(F['euc'] - F['ls4']))
print('[RES] ' + json.dumps(res), flush=True)
json.dump(res, open(R + f'chimis_n{n}_S{Sh}_chi{args.chifit}.json', 'w'), indent=1); print('[dumped]')
