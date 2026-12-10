"""states that the local design cannot tell apart ("design twins").
For each of 100 test states psi (shallow family, n=6), search a state phi that reproduces psi's design
expectations to within shot noise (mean chi^2 <= 1 at S=200) while having as little overlap with psi as possible.
Searched over (a) unrestricted pure states (2^n amplitudes) and (b) MPS of bond dimension 4.
Then simulate S=200 records from phi and run net / LS / MAP / chi^2 gate (paper's n=6,S=200 network and
validation-chosen hyperparameters). Reports gate pass rate and fidelity to phi and to psi."""
import json, numpy as np, torch
from common import OUT, Sys, CondDrop, onehot, fidelity
dev = torch.device('cuda:0'); torch.manual_seed(0); n = 6; Sh = 200
S = Sys(n, dev, shots=Sh); DES = S.design('local'); TAB = S.pauli_tables(DES); OHOT = onehot(DES, dev)
R = RB = OUT + '/'
net = CondDrop(4 * n, S.THETA).to(dev); net.load_state_dict(torch.load(RB + 'ckpt_n6_local_S200_s30000.pt', map_location=dev)); net.eval()
sel = json.load(open(RB + 'rescue_n6_local_S200.json'))['sel']; lam = float(sel['map'][0][3:]); Tm = sel['map'][1]; Tl = sel['mle'][1]
NT = 100
psi = S.shallow(NT, 999); e = S.expect(psi, TAB); var = (1 - e ** 2).clamp_min(1.0 / Sh) / Sh


def chi2(est, o, s=Sh):
    return (((est - o) ** 2) / ((1 - o ** 2).clamp_min(1.0 / s) / s)).mean(1)


def fit(o, init, iters, lam=0.0, ref=None):
    th = init.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=0.05)
    for _ in range(iters):
        st = S.th_to_state(th); loss = ((S.expect(st, TAB) - o) ** 2).mean(1)
        if lam > 0: loss = loss + lam * (1 - fidelity(st, ref))
        opt.zero_grad(); loss.mean().backward(); opt.step()
    return th.detach()


# gate threshold on validation, as in the paper
psv = S.shallow(200, 555); ov = S.measure(psv, TAB, 'indep', torch.Generator(device=dev).manual_seed(5555), None)
with torch.no_grad(): tau = chi2(S.expect(S.th_to_state(net(OHOT.unsqueeze(0).expand(200, -1, -1), ov)), TAB), ov).quantile(0.9).item()
print(f"[cfg] lam {lam} Tmap {Tm} Tls {Tl} tau {tau:.2f}", flush=True)


def search(kind, mu, restarts=4, iters=3000):
    """minimize mean chi2(phi vs psi's expectations) + mu * |<psi|phi>|^2."""
    best_phi = None; best_f = torch.ones(NT, device=dev); best_c = torch.full((NT,), 1e9, device=dev)
    S4 = Sys(n, dev, chi=4, shots=Sh)
    for r in range(restarts):
        g = torch.Generator(device=dev).manual_seed(100 + r)
        if kind == 'dense':
            x = torch.randn(NT, 2, S.D, device=dev, generator=g).requires_grad_(True)
            to_state = lambda x: (lambda z: z / z.norm(dim=1, keepdim=True))(torch.complex(x[:, 0], x[:, 1]))
        else:
            x = (0.3 * torch.randn(NT, S4.THETA, device=dev, generator=g)).requires_grad_(True); to_state = S4.th_to_state
        opt = torch.optim.Adam([x], lr=0.02)
        for it in range(iters):
            ph = to_state(x); c = (((S.expect(ph, TAB) - e) ** 2) / var).mean(1); f = fidelity(psi, ph)
            loss = (c + mu * Sh * f).mean()  # mu in units of chi^2 per unit overlap
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            ph = to_state(x); c = (((S.expect(ph, TAB) - e) ** 2) / var).mean(1); f = fidelity(psi, ph)
            ok = (c <= 1.0) & (f < best_f)
            best_f = torch.where(ok, f, best_f); best_c = torch.where(ok, c, best_c)
            best_phi = ph.clone() if best_phi is None else torch.where(ok.unsqueeze(1), ph, best_phi)
    return best_phi, best_f, best_c


out = {}
for kind in ['dense', 'mps4']:
    phi_b = None; f_b = torch.ones(NT, device=dev)
    for mu in [0.003, 0.01, 0.03, 0.1]:
        phi, f, c = search(kind, mu)
        m = f < f_b; f_b = torch.where(m, f, f_b); phi_b = phi if phi_b is None else torch.where(m.unsqueeze(1), phi, phi_b)
        print(f"[{kind} mu={mu}] twins with chi2<=1: overlap with psi median {f.median().item():.3f}, min {f.min().item():.3f}", flush=True)
    found = f_b < 1
    phi_b = torch.where(found.unsqueeze(1), phi_b, psi)
    # records from the twins; every estimator; fidelity to twin and to original
    o = S.measure(phi_b, TAB, 'indep', torch.Generator(device=dev).manual_seed(4242), None)
    with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(NT, -1, -1), o); stn = S.th_to_state(thn)
    r = chi2(S.expect(stn, TAB), o); routed = r > tau
    th_ls = fit(o, 0.1 * torch.randn(NT, S.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(0)), Tl)
    th_map = fit(o, thn, Tm, lam, stn.detach())
    est = {'net': stn, 'ls': S.th_to_state(th_ls), 'map': S.th_to_state(th_map)}
    est['gated'] = torch.where(routed.unsqueeze(1), est['ls'], est['map'])
    row = dict(n_found=int(found.sum()), overlap_twin_psi_median=f_b[found].median().item(), overlap_twin_psi_mean=f_b[found].mean().item(),
               routed=routed[found].float().mean().item())
    for k, st in est.items():
        row[f'{k}_fid_twin'] = fidelity(phi_b, st)[found].mean().item(); row[f'{k}_fid_psi'] = fidelity(psi, st)[found].mean().item()
    # reference: the same estimators on records of psi itself
    o0 = S.measure(psi, TAB, 'indep', torch.Generator(device=dev).manual_seed(4242), None)
    with torch.no_grad(): r0 = chi2(S.expect(S.th_to_state(net(OHOT.unsqueeze(0).expand(NT, -1, -1), o0)), TAB), o0)
    row['routed_on_psi'] = (r0 > tau)[found].float().mean().item()
    out[kind] = row
    print(f"[{kind}] {json.dumps(row)}", flush=True)
json.dump(out, open(R + 'twin_n6_S200.json', 'w'), indent=1); print('[dumped]', flush=True)
