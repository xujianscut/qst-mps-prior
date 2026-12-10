"""bitstring measurement model with the full multinomial likelihood.
Records are sampled exactly as in map_refine.py --meas basis (same generator stream, so the pooled means equal the
paper's bitstring records); in addition the per-setting outcome histograms are kept. Estimators:
  ls / wls        squared residual on pooled means, unweighted / weighted by 1/max(1-o^2,1/(S*cover))
  mn              multinomial maximum likelihood over the 9 settings' bitstring histograms (random init)
  mn2             mn started from the ls fit at T=100 (lr 0.01)
  map / mapmn     MAP refinement with ls / multinomial data term, anchored at the bitstring-trained network
All hyperparameters (T, lambda) chosen on validation (seed 555/5555), test once (999/4242)."""
import argparse, json, time, numpy as np, torch
from common import OUT, Sys, CondDrop, onehot, fidelity

ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=6); ap.add_argument('--shots', type=int, default=200)
args = ap.parse_args()
dev = torch.device('cuda:0'); torch.manual_seed(0); n, Sh = args.n, args.shots
S = Sys(n, dev, shots=Sh); DES = S.design('local'); TAB = S.pauli_tables(DES); K = len(DES); OHOT = onehot(DES, dev)
plan = S.setup_basis(DES); R = RB = OUT + '/'
net = CondDrop(4 * n, S.THETA).to(dev)
net.load_state_dict(torch.load(RB + f'ckpt_n{n}_local_S{Sh}_s30000_basis.pt', map_location=dev)); net.eval()
COVER = S._cover
ROT = []  # per setting: list of (q, U) rotations
for st, ids, masks in plan:
    ROT.append([(q, S._rot(st[q])) for q in range(n) if st[q] != 3])


def sample(psi, gen):
    """identical stream to Sys.sample_basis; returns pooled means (b,k) and histograms (b,9,D)."""
    b = psi.shape[0]; acc = torch.zeros(b, K, device=dev); H = torch.zeros(b, len(plan), S.D, device=dev)
    for si, (st, ids, masks) in enumerate(plan):
        phi = psi
        for q, U in ROT[si]: phi = S.apply_1q(phi, q, U)
        pr = phi.abs() ** 2; pr = pr / pr.sum(1, keepdim=True)
        outc = torch.multinomial(pr, Sh, replacement=True, generator=gen)
        val = 1 - 2 * S.parity[outc.unsqueeze(-1) & masks.view(1, 1, -1)]
        acc[:, ids] += val.float().mean(1)
        H[:, si].scatter_add_(1, outc, torch.ones_like(outc, dtype=torch.float))
    return acc / COVER, H


def probs(psi):
    out = []
    for si in range(len(plan)):
        phi = psi
        for q, U in ROT[si]: phi = S.apply_1q(phi, q, U)
        out.append(phi.abs() ** 2)
    return torch.stack(out, 1)  # (b,9,D)


def data_term(th, o, H, kind):
    st = S.th_to_state(th)
    if kind == 'ls': return ((S.expect(st, TAB) - o) ** 2).mean(1)
    if kind == 'wls': return ((S.expect(st, TAB) - o) ** 2 / ((1 - o ** 2).clamp_min(1.0 / Sh) / COVER)).mean(1) / Sh
    p = probs(st).clamp_min(1e-12)
    return -(H * torch.log(p)).sum((1, 2)) / (len(plan) * Sh)


def fit(o, H, init, iters, kind, lam=0.0, ref=None, ckp=(), lr=0.05):
    th = init.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=lr); rec = {}
    if 0 in ckp: rec[0] = th.detach().clone()
    for it in range(1, iters + 1):
        loss = data_term(th, o, H, kind)
        if lam > 0: loss = loss + lam * (1 - fidelity(S.th_to_state(th), ref))
        opt.zero_grad(); loss.mean().backward(); opt.step()
        if it in ckp: rec[it] = th.detach().clone()
    return th.detach(), rec


TS = [0, 10, 25, 50, 100, 200, 500]; TSC = [10, 25, 50, 100, 200, 500, 1000, 2000]
LAMS = [0.001, 0.003, 0.01, 0.03, 0.1]; LAMN = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def evaluate(o, H):
    out = {}
    with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(o.shape[0], -1, -1), o)
    psn = S.th_to_state(thn).detach(); out['net'] = {0: thn}
    init = 0.1 * torch.randn(o.shape[0], S.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
    for kind in ['ls', 'wls', 'mn']: _, out[kind] = fit(o, H, init, max(TSC), kind, ckp=TSC)
    _, out['mn2'] = fit(o, H, out['ls'][100], max(TSC), 'mn', ckp=TSC, lr=0.01)
    _, out['wls2'] = fit(o, H, out['ls'][100], max(TSC), 'wls', ckp=TSC, lr=0.01)
    for lam in LAMS: _, out[f'map{lam}'] = fit(o, H, thn, max(TS), 'ls', lam, psn, ckp=TS)
    for lam in LAMN: _, out[f'mapmn{lam}'] = fit(o, H, thn, max(TS), 'mn', lam, psn, ckp=TS)
    return out


def group(k):
    for p in ['mapmn', 'map']:
        if k.startswith(p): return p
    return k


def make(seed, nseed):
    psi = S.shallow(200, seed); o, H = sample(psi, torch.Generator(device=dev).manual_seed(nseed)); return psi, o, H


t0 = time.time(); psv, ov, Hv = make(555, 5555); EV = evaluate(ov, Hv); best = {}
for k, d in EV.items():
    for T, th in d.items():
        f = fidelity(psv, S.th_to_state(th)).mean().item(); g = group(k)
        if g not in best or f > best[g][2]: best[g] = (k, T, f)
print(f"[val {time.time()-t0:.0f}s] " + " | ".join(f"{g}: {b[0]} T={b[1]} {b[2]:.4f}" for g, b in best.items()), flush=True)
cls = max(['ls', 'wls', 'mn', 'mn2', 'wls2'], key=lambda g: best[g][2])
pst, ot, Ht = make(999, 4242); ET = evaluate(ot, Ht)
Fd = {g: fidelity(pst, S.th_to_state(ET[b[0]][b[1]])) for g, b in best.items()}
res = dict(n=n, shots=Sh, sel={g: list(b) for g, b in best.items()}, best_classical=cls, test={})
for g, f in Fd.items():
    d = f - Fd[cls]
    res['test'][g] = dict(fid=f.mean().item(), q10=f.quantile(0.1).item(), d_cls=d.mean().item(), se=(d.std() / np.sqrt(len(d))).item(), win=(d > 0).float().mean().item())
    print(f"[TEST] {g:6s} fid {f.mean().item():.4f} q10 {f.quantile(0.1).item():.3f} | vs best classical [{cls}] {d.mean().item():+.4f} ({(d.std()/np.sqrt(len(d))).item():.4f}) win {(d>0).float().mean().item()*100:.0f}%", flush=True)
json.dump(res, open(R + f'lik_n{n}_S{Sh}.json', 'w'), indent=1); print('[dumped]', flush=True)
