"""Family-mean prior control at n >= 16 with native MPS contraction (section 7.9).
The family prior is a single fixed MPS theta_0 that maximizes the mean fidelity to the training family (fitted by
Adam on the 2x10^4 training states, started at the mean-angle circuit). MAP with this fixed prior:
  min_theta R(theta) + lam (1 - F(psi_theta, psi_0)),
initialized either at random (as LS) or at theta_0; lam, T and the initialization chosen on validation (seed 555 /
5555), tested once (seed 999 / 4242), exactly the records of scaling_baselines.py. LS, the selected classical fit and MAP with the
network prior are recomputed with the hyperparameters stored in big_*.json, so all rows are paired."""
import argparse, json, os, numpy as np, torch
from mps_native import MPSSys
from common import OUT, CondDrop, onehot
ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=16); ap.add_argument('--shots', type=int, default=200)
args = ap.parse_args()
dev = torch.device('cuda:0'); torch.manual_seed(0)
n, Sh = args.n, args.shots
R = RB = OUT + '/'
tag = f"big_n{n}_chi2_shallow_S{Sh}"
M = MPSSys(n, dev, chi=2, shots=Sh); DES = M.design('local'); OPS = M.ops(DES); OHOT = onehot(DES, dev)
meta = json.load(open(R + tag + '.json')); sel = meta['sel']; cls = meta['best_classical']
old = RB + f"ckpt_n{n}_local_S{Sh}_s30000.pt"
ck = old if (n <= 10 and os.path.exists(old)) else R + f"ckpt_{tag}.pt"
net = CondDrop(4 * n, M.THETA).to(dev); net.load_state_dict(torch.load(ck, map_location=dev)); net.eval()
TR = M.family('shallow', 20000, seed=1)

# ---- fixed family prior theta_0 ----
g0 = torch.Generator(device=dev).manual_seed(3)
mean_ang = M.cores_to_th(M.pad_to_shapes(M.circuit([torch.full((1, n), np.pi / 2, device=dev), torch.zeros(1, n, device=dev)], 1, 2)))
th0 = mean_ang.clone().requires_grad_(True); opt = torch.optim.Adam([th0], lr=0.01)
for it in range(3000):
    idx = torch.randint(0, TR.shape[0], (1024,), device=dev, generator=g0)
    l = (1 - M.fid(th0.expand(1024, -1), TR[idx])).mean(); opt.zero_grad(); l.backward(); opt.step()
th0 = th0.detach()
with torch.no_grad():
    f_mean_ang = torch.cat([M.fid(mean_ang.repeat(min(4096, 20000 - i), 1), TR[i:i + 4096]) for i in range(0, 20000, 4096)]).mean().item()
    f_th0 = torch.cat([M.fid(th0.repeat(min(4096, 20000 - i), 1), TR[i:i + 4096]) for i in range(0, 20000, 4096)]).mean().item()
print(f"[prior] mean fidelity to training family: mean-angle {f_mean_ang:.4f}, fitted theta_0 {f_th0:.4f}", flush=True)


def make_set(seed, nseed):
    cs = M.split_cores(M.family('shallow', 200, seed=seed, spread=0.6)); te = M.expect_cs(cs, OPS)
    g = torch.Generator(device=dev).manual_seed(nseed)
    return cs, te + torch.sqrt(((1 - te ** 2).clamp_min(0)) / Sh) * torch.randn(te.shape, device=dev, generator=g)


def data_term(e, o, kind):
    if kind == 'ls': return ((e - o) ** 2).mean(1)
    if kind == 'wls': return ((e - o) ** 2 / (1 - o ** 2).clamp_min(1.0 / Sh)).mean(1)
    v = (1 - e ** 2).clamp_min(1.0 / Sh); return ((e - o) ** 2 / v + torch.log(v) / Sh).mean(1)


def fit(o, init, iters, kind='ls', lam=0.0, ref=None, ckp=(), lr=0.05):
    th = init.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=lr); rec = {}
    refc = M.split_cores(ref) if ref is not None else None
    for it in range(1, iters + 1):
        cs = M.split_cores(th); loss = data_term(M.expect_cs(cs, OPS), o, kind)
        if lam > 0: loss = loss + lam * (1 - M.fid_cs(cs, refc))
        opt.zero_grad(); loss.mean().backward(); opt.step()
        if it in ckp: rec[it] = th.detach().clone()
    return th.detach(), rec


TS = [10, 25, 50, 100, 200, 500]; LAMS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def rinit(o): return 0.1 * torch.randn(o.shape[0], M.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0))


def fam_runs(o):
    out = {}; ref = th0.repeat(o.shape[0], 1)
    for start in ['rand', 'th0']:
        init = rinit(o) if start == 'rand' else ref
        for lam in LAMS:
            _, rec = fit(o, init, max(TS), 'ls', lam, ref, ckp=TS)
            for T, th in rec.items(): out[(start, lam, T)] = th
    return out


csv, ov = make_set(555, 5555); Fv = {k: M.fid_cs(csv, M.split_cores(v)).mean().item() for k, v in fam_runs(ov).items()}
bk = max(Fv, key=Fv.get); print(f"[val] fam best {bk} {Fv[bk]:.4f}", flush=True)

cst, ot = make_set(999, 4242); fidc = lambda th: M.fid_cs(cst, M.split_cores(th))
with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(200, -1, -1), ot)
init = rinit(ot)
F = {}
F['ls'] = fidc(fit(ot, init, sel['ls'][1], 'ls')[0])
if cls.endswith('2'): F['cls'] = fidc(fit(ot, fit(ot, init, 100, 'ls')[0], sel[cls][1], cls[:-1], lr=0.01)[0])
else: F['cls'] = fidc(fit(ot, init, sel[cls][1], cls)[0])
F['map'] = fidc(fit(ot, thn, sel['map'][1], 'ls', float(sel['map'][0][3:]), thn)[0])
start, lam, T = bk; ref = th0.repeat(200, 1)
F['fam'] = fidc(fit(ot, init if start == 'rand' else ref, T, 'ls', lam, ref)[0])
F['prior_only'] = fidc(ref)


def stat(d): return dict(mean=d.mean().item(), se=(d.std() / np.sqrt(len(d))).item(), wins=(d > 0).float().mean().item())


res = dict(tag=tag, cls_name=cls, fam_sel=list(map(str, bk)), prior_fid_train=dict(mean_angle=f_mean_ang, theta0=f_th0),
           fid={k: v.mean().item() for k, v in F.items()}, check_json={k: meta['test'][k]['fid'] for k in ['ls', cls, 'map']},
           fam_minus_ls=stat(F['fam'] - F['ls']), fam_minus_cls=stat(F['fam'] - F['cls']), map_minus_ls=stat(F['map'] - F['ls']),
           map_minus_cls=stat(F['map'] - F['cls']), map_minus_fam=stat(F['map'] - F['fam']))
res['share_of_map_gain_over_ls'] = res['fam_minus_ls']['mean'] / res['map_minus_ls']['mean']
print('[RES] ' + json.dumps(res), flush=True)
json.dump(res, open(R + f'fam_{tag}.json', 'w'), indent=1); print('[dumped]')
