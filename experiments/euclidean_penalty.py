"""is the gauge-invariant fidelity penalty needed? Replace it by the generic semi-amortized
Euclidean penalty in core coordinates, lam * mean_i (theta_i - theta_hat_i)^2, same warm start, same optimizer.
lam and T chosen on validation (seed 555/5555); test seed 999/4242; n = 6, 8, 10; S = 200."""
import json, numpy as np, torch
from common import OUT, Sys, CondDrop, onehot, fidelity
dev = torch.device('cuda:0'); R = RB = OUT + '/'
TS = [10, 25, 50, 100, 200, 500]; out = {}
for n in [6, 8, 10]:
    S = Sys(n, dev, shots=200); DES = S.design('local'); TAB = S.pauli_tables(DES); OHOT = onehot(DES, dev)
    net = CondDrop(4 * n, S.THETA).to(dev); net.load_state_dict(torch.load(RB + f'ckpt_n{n}_local_S200_s30000.pt', map_location=dev)); net.eval()
    meta = json.load(open(R + f'big_n{n}_chi2_shallow_S200.json')); lamF = float(meta['sel']['map'][0][3:]); TF = meta['sel']['map'][1]
    def data(seed, nseed):
        psi = S.shallow(200, seed); o = S.measure(psi, TAB, 'indep', torch.Generator(device=dev).manual_seed(nseed), None)
        with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(200, -1, -1), o)
        return psi, o, thn
    def run(psi, o, thn, kind, lam, Tlist):
        th = thn.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=0.05); ref = S.th_to_state(thn).detach(); res = {}
        for it in range(1, max(Tlist) + 1):
            st = S.th_to_state(th); l = ((S.expect(st, TAB) - o) ** 2).mean(1)
            l = l + (lam * (1 - fidelity(st, ref)) if kind == 'fid' else lam * ((th - thn) ** 2).mean(1))
            opt.zero_grad(); l.mean().backward(); opt.step()
            if it in Tlist:
                with torch.no_grad(): res[it] = fidelity(psi, S.th_to_state(th))
        return res
    pv, ov, nv = data(555, 5555); best = (None, None, -1)
    for lam in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]:
        for T, f in run(pv, ov, nv, 'ridge', lam, TS).items():
            if f.mean().item() > best[2]: best = (lam, T, f.mean().item())
    pt, ot, nt = data(999, 4242)
    fr = run(pt, ot, nt, 'ridge', best[0], [best[1]])[best[1]]; ff = run(pt, ot, nt, 'fid', lamF, [TF])[TF]
    with torch.no_grad(): f0 = fidelity(pt, S.th_to_state(nt))
    d = ff - fr
    out[n] = dict(ridge_lam=best[0], ridge_T=best[1], ridge=fr.mean().item(), fidmap=ff.mean().item(), net=f0.mean().item(),
                  fid_minus_ridge=d.mean().item(), se=(d.std() / np.sqrt(len(d))).item(), fid_wins=(d > 0).float().mean().item())
    print(f"[n={n}] {json.dumps(out[n])}", flush=True)
json.dump(out, open(R + 'ridge.json', 'w'), indent=1); print('[dumped]')
