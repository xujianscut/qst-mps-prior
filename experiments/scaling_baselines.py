"""Baselines, scaling and shifts on the native MPS pipeline (no 2^n vectors).
Same protocol as map_refine.py: hyperparameters chosen on validation (seed 555 / noise 5555), test once (seed 999 /
noise 4242), 200 states each, independent Gaussian shot model, local design.
Estimators (all on the same records):
  net          amortized estimator
  ls           prior-free MPS fit, unweighted squared residual (paper's "MLE")
  wls          variance-weighted residual, weights 1/max(1-o^2,1/S)
  nll          exact Gaussian likelihood of the simulation model, variance (1-e^2)/S from the model state
  warm         ls warm-started at the network (lambda=0)
  map / mapnll MAP refinement with ls / nll data term
  nn{N}        nearest neighbour in measurement space over a bank of N family states (noiseless expectations)
  nnmap{N}     MAP refinement with the NN state as anchor and initialization (ls data term)
Gate: chi^2 of the network's estimate, tau = 0.9-quantile on validation, gated = map if r<=tau else best classical.
Shifts: wider angle spread, fewer shots, and (for the chi=2 shallow model) two-ladder states of bond dim 4.
For n<=10, chi=2, shallow, the paper's checkpoints are reused, so n<=10 rows reproduce Table 2 records exactly."""
import argparse, json, time, os, numpy as np, torch
from mps_native import MPSSys
from common import OUT, CondDrop, onehot, conf_Q

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=16); ap.add_argument('--chi', type=int, default=2)
ap.add_argument('--family', default='shallow', choices=['shallow', 'deep2'])
ap.add_argument('--shots', type=int, default=200); ap.add_argument('--steps', type=int, default=30000)
ap.add_argument('--ntrain', type=int, default=20000); ap.add_argument('--ntest', type=int, default=200)
ap.add_argument('--banks', default='20000,200000'); ap.add_argument('--tmax', type=int, default=500)
ap.add_argument('--noshift', type=int, default=0); ap.add_argument('--loss', default='fid', choices=['fid', 'logfid']); ap.add_argument('--tag', default='')
args = ap.parse_args()
dev = torch.device('cuda:0'); torch.manual_seed(0); np.random.seed(0)
n, Sh = args.n, args.shots
M = MPSSys(n, dev, chi=args.chi, shots=Sh)
DES = M.design('local'); K = len(DES); OPS = M.ops(DES); OHOT = onehot(DES, dev)
OH = M.obs_held(); OPSH = M.ops(OH)
R = RB = OUT + '/'
tag = f"big_n{n}_chi{args.chi}_{args.family}_S{Sh}{args.tag}"
print(f"[cfg] {tag} K={K} THETA={M.THETA}", flush=True)
LOG = {}


def tic(): torch.cuda.synchronize(); return time.time()


# ---------------- network ----------------
net = CondDrop(4 * n, M.THETA).to(dev)
t0 = tic(); TR = M.family(args.family, args.ntrain, seed=1); LOG['t_gen_train_s'] = tic() - t0
old = RB + f"ckpt_n{n}_local_S{Sh}_s30000.pt"
ck = R + f"ckpt_{tag}.pt"
if n <= 10 and args.chi == 2 and args.family == 'shallow' and os.path.exists(old) and args.steps == 30000:
    net.load_state_dict(torch.load(old, map_location=dev)); t_train = json.load(open(old + '.json'))['t_train_s']; ck = old
elif os.path.exists(ck):
    net.load_state_dict(torch.load(ck, map_location=dev)); t_train = json.load(open(ck + '.json'))['t_train_s']
else:
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gtr = torch.Generator(device=dev).manual_seed(7); t0 = tic()
    for it in range(1, args.steps + 1):
        bidx = torch.randint(0, TR.shape[0], (256,), device=dev, generator=gtr); thb = TR[bidx]
        with torch.no_grad(): obs = M.measure(thb, OPS, gtr)
        pred = net(OHOT.unsqueeze(0).expand(256, -1, -1), obs)
        loss = (1 - M.fid(pred, thb)).mean() if args.loss == 'fid' else (-M.logfid(pred, thb) / n).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 5000 == 0: print(f"  it {it} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    t_train = tic() - t0
    torch.save(net.state_dict(), ck); json.dump({'t_train_s': t_train}, open(ck + '.json', 'w'))
net.eval()
LOG['t_train_s'] = t_train; LOG['net_params'] = sum(p.numel() for p in net.parameters())
print(f"[train] {t_train:.0f}s, params {LOG['net_params']}", flush=True)


def make_set(seed, nseed, spread=0.6, shots=None, family=None, N=None):
    fam = family or args.family; N = N or args.ntest
    if fam == args.family or (fam == 'shallow'):
        Mx = M if (fam == args.family or args.chi >= 2) else M
        th = Mx.family(fam, N, seed=seed, spread=spread); cs = M.split_cores(th)
    else:  # deep2 truth for a chi=2 model: keep its own chi=4 cores
        M4 = MPSSys(n, dev, chi=4); cs = M4.split_cores(M4.family('deep2', N, seed=seed, spread=spread))
    S = Sh if shots is None else shots
    te = M.expect_cs(cs, OPS)
    g = torch.Generator(device=dev).manual_seed(nseed)
    o = te + torch.sqrt(((1 - te ** 2).clamp_min(0)) / S) * torch.randn(te.shape, device=dev, generator=g)
    return cs, o


def fidc(cs, th):
    return M.fid_cs(cs, M.split_cores(th))


def net_pred(o):
    with torch.no_grad(): return net(OHOT.unsqueeze(0).expand(o.shape[0], -1, -1), o)


def data_term(e, o, kind, S):
    if kind == 'ls': return ((e - o) ** 2).mean(1)
    if kind == 'wls': return ((e - o) ** 2 / (1 - o ** 2).clamp_min(1.0 / S)).mean(1)
    v = (1 - e ** 2).clamp_min(1.0 / S)
    return ((e - o) ** 2 / v + torch.log(v) / S).mean(1)


def fit(o, init, iters, kind='ls', lam=0.0, ref=None, ckp=(), S=None, lr=0.05):
    S = S or Sh
    th = init.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=lr); rec = {}
    refc = M.split_cores(ref) if ref is not None else None
    if 0 in ckp: rec[0] = th.detach().clone()
    for it in range(1, iters + 1):
        cs = M.split_cores(th); loss = data_term(M.expect_cs(cs, OPS), o, kind, S)
        if lam > 0: loss = loss + lam * (1 - M.fid_cs(cs, refc))
        opt.zero_grad(); loss.mean().backward(); opt.step()
        if it in ckp: rec[it] = th.detach().clone()
    return th.detach(), rec


TS = [t for t in [0, 10, 25, 50, 100, 200, 500, 1000] if t <= args.tmax]
TSC = TS[1:] + [t for t in [1000, 2000] if t > max(TS) and args.tmax >= 500]
LAMS = [0.001, 0.003, 0.01, 0.03, 0.1]
LAMN = [0.01, 0.03, 0.1, 0.3, 1.0]  # nll data term is ~1/(1-e^2) larger than ls

# ---------------- NN banks (noiseless expectations) ----------------
banks = {}
for Nb in [int(x) for x in args.banks.split(',') if x]:
    t0 = tic()
    thb = TR if Nb == args.ntrain else M.family(args.family, Nb, seed=11)
    eb = torch.cat([M.expect(thb[i:i + 4096], OPS) for i in range(0, Nb, 4096)])
    banks[Nb] = (thb, eb); LOG[f't_bank{Nb}_s'] = tic() - t0
print(f"[banks] {list(banks)}", flush=True)


def nn_pred(o, Nb):
    thb, eb = banks[Nb]; best = torch.full((o.shape[0],), float('inf'), device=dev); arg = torch.zeros(o.shape[0], dtype=torch.long, device=dev)
    for i in range(0, eb.shape[0], 65536):
        d = torch.cdist(o, eb[i:i + 65536]); v, a = d.min(1); m = v < best; best = torch.where(m, v, best); arg = torch.where(m, a + i, arg)
    return thb[arg]


def evaluate(o):
    out = {}; S = Sh
    thn = net_pred(o); out['net'] = {0: thn}
    init = 0.1 * torch.randn(o.shape[0], M.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
    for kind in ['ls', 'wls', 'nll']:
        _, out[kind] = fit(o, init, max(TSC), kind, ckp=TSC)
    # two-stage classical: unweighted fit (T=100) then weighted / exact likelihood at a smaller step size
    th_ls100 = out['ls'][min(100, max(TSC))]
    for kind in ['wls', 'nll']:
        _, out[kind + '2'] = fit(o, th_ls100, max(TSC), kind, ckp=TSC, lr=0.01)
    _, out['warm'] = fit(o, thn, max(TS), 'ls', ckp=TS)
    for lam in LAMS: _, out[f'map{lam}'] = fit(o, thn, max(TS), 'ls', lam, thn, ckp=TS)
    for lam in LAMN: _, out[f'mapnll{lam}'] = fit(o, thn, max(TS), 'nll', lam, thn, ckp=TS)
    for Nb in banks:
        thnn = nn_pred(o, Nb); out[f'nn{Nb}'] = {0: thnn}
        for lam in LAMS: _, out[f'nnmap{Nb}_{lam}'] = fit(o, thnn, max(TS), 'ls', lam, thnn, ckp=TS)
    return out


def fids(cs, d): return {k: fidc(cs, v) for k, v in d.items()}


def group(name):
    for p in ['mapnll', 'map', 'nnmap']:
        if name.startswith(p):
            return p + (name[len(p):].split('_')[0] if p == 'nnmap' else '')
    return name


t0 = tic(); csv, ov = make_set(555, 5555); EV = evaluate(ov); LOG['t_eval_val_s'] = tic() - t0
best = {}
for name, d in EV.items():
    f = fids(csv, d); T = max(f, key=lambda k: f[k].mean().item()); g = group(name); v = f[T].mean().item()
    if g not in best or v > best[g][2]: best[g] = (name, T, v)
print(f"[time] val eval {LOG['t_eval_val_s']:.0f}s", flush=True)
print("[val] " + " | ".join(f"{g}: {b[0]} T={b[1]} {b[2]:.4f}" for g, b in best.items()), flush=True)
cls = max(['ls', 'wls', 'nll', 'wls2', 'nll2'], key=lambda g: best[g][2])

# gate threshold
def chi2(o, th, S):
    e = M.expect(th, OPS); return (((e - o) ** 2) / ((1 - o ** 2).clamp_min(1.0 / S) / S)).mean(1)
tau = chi2(ov, net_pred(ov), Sh).quantile(0.9).item()

t0 = tic(); cst, ot = make_set(999, 4242); ET = evaluate(ot); LOG['t_eval_test_s'] = tic() - t0
res = dict(tag=tag, n=n, chi=args.chi, family=args.family, shots=Sh, K=K, log=LOG, sel={g: list(b) for g, b in best.items()}, best_classical=cls, tau=tau)
test = {}
F = {g: fidc(cst, ET[b[0]][b[1]]) for g, b in best.items()}
r_t = chi2(ot, net_pred(ot), Sh); gmask = r_t > tau
F['gated'] = torch.where(gmask, F[cls], F['map'])
for g, f in F.items():
    d = f - F['ls']; dc = f - F[cls]
    test[g] = dict(fid=f.mean().item(), q10=f.quantile(0.1).item(), d_ls=d.mean().item(), se_ls=(d.std() / np.sqrt(len(d))).item(),
                   win_ls=(d > 0).float().mean().item(), d_cls=dc.mean().item(), se_cls=(dc.std() / np.sqrt(len(dc))).item(),
                   win_cls=(dc > 0).float().mean().item())
    print(f"[TEST] {g:12s} fid {f.mean().item():.4f} q10 {f.quantile(0.1).item():.3f} | vs ls {d.mean().item():+.4f}({(d.std()/np.sqrt(len(d))).item():.4f}) "
          f"| vs best-classical[{cls}] {dc.mean().item():+.4f}({(dc.std()/np.sqrt(len(dc))).item():.4f}) win {(dc>0).float().mean().item()*100:.0f}%", flush=True)
test['gated']['frac_routed'] = gmask.float().mean().item()
res['test'] = test
# held-out observables MAE
oHt = M.expect_cs(cst, OPSH)
res['heldMAE'] = {g: (M.expect(ET[b[0]][b[1]], OPSH) - oHt).abs().mean().item() for g, b in best.items()}
print("[heldMAE] " + " ".join(f"{g} {v:.4f}" for g, v in res['heldMAE'].items()), flush=True)

# per-state compute (batched, 200 states)
def timed(fn):
    fn(); t0 = tic(); fn(); return (tic() - t0) / args.ntest * 1e3
nmT = best['map']; clT = best[cls]
lam_map = float(nmT[0][3:])
res['ms_per_state'] = dict(net=timed(lambda: net_pred(ot)),
                           classical=timed(lambda: fit(ot, 0.1 * torch.randn(args.ntest, M.THETA, device=dev), clT[1], cls.rstrip('2'))),
                           map=timed(lambda: fit(ot, net_pred(ot), nmT[1], 'ls', lam_map, net_pred(ot))))
print(f"[cost] {res['ms_per_state']}", flush=True)

# ---------------- shifts with the gate ----------------
shifts = []
if not args.noshift:
    conds = [('spread', 0.9), ('spread', 1.2)] + ([('shots', 50)] if Sh > 50 else []) + ([('family', 'deep2')] if args.family == 'shallow' else [])
    for kind, val in conds:
        csx, ox = make_set(31337, 99, spread=val if kind == 'spread' else 0.6, shots=val if kind == 'shots' else None,
                           family='deep2' if kind == 'family' else None)
        S = val if kind == 'shots' else Sh
        thn = net_pred(ox)
        init = 0.1 * torch.randn(ox.shape[0], M.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
        if cls.endswith('2'):
            t100, _ = fit(ox, init, 100, 'ls', S=S); th_cls, _ = fit(ox, t100, clT[1], cls[:-1], S=S, lr=0.01)
        else: th_cls, _ = fit(ox, init, clT[1], cls, S=S)
        th_ls, _ = fit(ox, init, best['ls'][1], 'ls', S=S)
        th_map, _ = fit(ox, thn, nmT[1], 'ls', lam_map, thn, S=S)
        r = chi2(ox, thn, S); gm = r > tau
        fn_, fc, fl, fm = fidc(csx, thn), fidc(csx, th_cls), fidc(csx, th_ls), fidc(csx, th_map)
        fg = torch.where(gm, fc, fm); d = fg - fc
        row = dict(kind=kind, val=val, routed=gm.float().mean().item(), net=fn_.mean().item(), cls=fc.mean().item(), ls=fl.mean().item(),
                   map=fm.mean().item(), gated=fg.mean().item(), gated_minus_cls=d.mean().item(), se=(d.std() / np.sqrt(len(d))).item())
        shifts.append(row)
        print(f"[SHIFT {kind}={val}] routed {row['routed']*100:.0f}% | net {row['net']:.3f} {cls} {row['cls']:.3f} ls {row['ls']:.3f} map {row['map']:.3f} "
              f"gated {row['gated']:.3f} (gated-{cls} {row['gated_minus_cls']:+.4f}+-{row['se']:.4f})", flush=True)
res['shift'] = shifts
json.dump(res, open(R + tag + '.json', 'w'), indent=1); print('[dumped]', flush=True)
