"""marginal vs simultaneous conformal coverage for held-out observables.
Paper's per-observable fixed-scale intervals (Q_O from validation residuals) give marginal coverage per
observable. Here we also report (i) the fraction of test states whose held-out observables are ALL covered by
those intervals, and (ii) simultaneous intervals from the max-score s = max_O |err_O| / Q_O^{marg}, calibrated
on validation (split conformal on a scalar score -> joint coverage >= 90% per state), with their width.
Estimators: LS and MAP with the paper's validation-chosen hyperparameters; n = 6, 8, 10; S = 200."""
import json, numpy as np, torch
from common import OUT, Sys, CondDrop, onehot, fidelity, conf_Q
dev = torch.device('cuda:0'); R = RB = OUT + '/'
out = {}
for n in [6, 8, 10]:
    S = Sys(n, dev, shots=200); DES = S.design('local'); TAB = S.pauli_tables(DES); OHOT = onehot(DES, dev); THt = S.pauli_tables(S.obs_held())
    sel = json.load(open(RB + f'rescue_n{n}_local_S200.json'))['sel']; lam = float(sel['map'][0][3:]); Tm = sel['map'][1]; Tl = sel['mle'][1]
    net = CondDrop(4 * n, S.THETA).to(dev); net.load_state_dict(torch.load(RB + f'ckpt_n{n}_local_S200_s30000.pt', map_location=dev)); net.eval()
    def fit(o, init, iters, lam=0.0, ref=None):
        th = init.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=0.05)
        for _ in range(iters):
            st = S.th_to_state(th); loss = ((S.expect(st, TAB) - o) ** 2).mean(1)
            if lam > 0: loss = loss + lam * (1 - fidelity(st, ref))
            opt.zero_grad(); loss.mean().backward(); opt.step()
        return th.detach()
    def preds(seed, nseed):
        psi = S.shallow(200, seed); o = S.measure(psi, TAB, 'indep', torch.Generator(device=dev).manual_seed(nseed), None)
        with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(200, -1, -1), o); stn = S.th_to_state(thn)
        tl = fit(o, 0.1 * torch.randn(200, S.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0)), Tl)
        tm = fit(o, thn, Tm, lam, stn.detach()); tru = S.expect(psi, THt)
        return tru, {'ls': S.expect(S.th_to_state(tl), THt).detach(), 'map': S.expect(S.th_to_state(tm), THt).detach()}
    tv, Pv = preds(555, 5555); tt, Pt = preds(999, 4242); row = {}
    for k in Pv:
        ev = (Pv[k] - tv).abs(); et = (Pt[k] - tt).abs()
        Q = conf_Q(ev, 0.9)  # per-observable marginal multipliers
        cov_marg = (et <= Q).float().mean().item(); all_cov = (et <= Q).all(1).float().mean().item()
        # simultaneous: scalar score per state = max_O err_O / Q_O, calibrated at 90%
        Qs = conf_Q((ev / Q).amax(1, keepdim=True), 0.9)[0]
        all_cov_sim = ((et / Q).amax(1) <= Qs).float().mean().item()
        wid_m = (2 * Q).mean().item(); wid_s = (2 * Q * Qs).mean().item()
        row[k] = dict(marginal_cov=cov_marg, all_covered_marginal=all_cov, simultaneous_cov=all_cov_sim, width_marginal=wid_m,
                      width_simultaneous=wid_s, inflation=Qs.item(), n_obs=int(tt.shape[1]))
        print(f"[n={n} {k}] marginal cov {cov_marg*100:.1f}% (all-covered per state {all_cov*100:.0f}%), width {wid_m:.3f} | "
              f"simultaneous cov {all_cov_sim*100:.0f}% width {wid_s:.3f} (x{Qs.item():.2f}), {tt.shape[1]} obs", flush=True)
    out[n] = row
json.dump(out, open(R + 'simul.json', 'w'), indent=1); print('[dumped]')
