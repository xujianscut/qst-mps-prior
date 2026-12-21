"""Extended hardware evaluation on the ibm_pittsburgh SamplerV2 records (section 7.10).
Same networks, hyperparameters, gate thresholds and estimators as hardware_eval.py (validation-selected in simulation).
Adds, per n:
  * MAP minus LS (paired, SE, wins) next to MAP minus the selected classical fit;
  * cross-budget comparison: MAP on the first 200 shots against LS / selected fit on all 1000 shots (same states);
  * consistency with the device: reconstructions from the first 200 shots of each setting are compared with the
    design values estimated from the remaining 800 shots (held out), and with the ideal expectations.
Fidelity is to the ideal circuit output. Classical fits are averaged over five random initializations."""
import json, os, sys, numpy as np, torch
from mps_native import MPSSys
from common import OUT, CondDrop, onehot
dev = torch.device('cuda:0'); torch.manual_seed(0)
R = RB = OUT + '/'; HW = os.environ.get('QST_HW_DIR', 'data') + '/'
NS = [int(x) for x in sys.argv[1].split(',')]
OUTF = sys.argv[2] if len(sys.argv) > 2 else R + 'hweval2.json'
out = {}


def pooled(bits, settings, DES, a, b_):
    """bits (M,9,shots,n) -> (M,k) pooled parity means over covering settings, shots a..b_-1."""
    b = torch.tensor(bits[:, :, a:b_].astype(np.int64), device=dev)
    M_, _, _, n = b.shape; o = torch.zeros(M_, len(DES), device=dev)
    for j, v in enumerate(DES):
        acc = []
        for s in range(9):
            if all(v[q] == 0 or v[q] == settings[s][q] for q in range(n)):
                qs = [q for q in range(n) if v[q]]
                acc.append((1 - 2 * (b[:, s][:, :, qs].sum(-1) % 2)).float().mean(1))
        o[:, j] = torch.stack(acc).mean(0)
    return o


def stat(d):
    return dict(mean=d.mean().item(), se=(d.std() / np.sqrt(len(d))).item(), wins=(d > 0).float().mean().item())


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

    def fidt(th): return Mx.fid_cs(truth, Mx.split_cores(th))
    def mae(th, ref): return (Mx.expect(th, OPS) - ref).abs().mean(1)

    held = pooled(d['bits'], d['settings'], DES, 200, 1000)  # device design values from held-out shots
    per = {}
    for S in [200, 1000]:
        o = pooled(d['bits'], d['settings'], DES, 0, S)
        with torch.no_grad(): thn = net(OHOT.unsqueeze(0).expand(o.shape[0], -1, -1), o)
        fl, fc, ml, mc, il, ic = [], [], [], [], [], []
        for r in range(5):
            init = 0.1 * torch.randn(o.shape[0], Mx.THETA, device=dev, generator=torch.Generator(device=dev).manual_seed(r))
            tl = fit(o, init, sel['ls'][1], 'ls', S=S)
            if cls.endswith('2'):
                tc = fit(o, fit(o, init, 100, 'ls', S=S), sel[cls][1], cls[:-1], lr=0.01, S=S)
            else: tc = fit(o, init, sel[cls][1], cls, S=S)
            fl.append(fidt(tl)); fc.append(fidt(tc))
            ml.append(mae(tl, held)); mc.append(mae(tc, held)); il.append(mae(tl, ideal)); ic.append(mae(tc, ideal))
        A = lambda x: torch.stack(x).mean(0)
        lam = float(sel['map'][0][3:]); tm = fit(o, thn, sel['map'][1], 'ls', lam, thn, S=S)
        en = Mx.expect(thn, OPS); r_ = (((en - o) ** 2) / ((1 - o ** 2).clamp_min(1.0 / S) / S)).mean(1); g = r_ > tau
        per[S] = dict(net=fidt(thn), ls=A(fl), cls=A(fc), map=fidt(tm), g=g,
                      held=dict(ls=A(ml), cls=A(mc), map=mae(tm, held), net=mae(thn, held), record=(o - held).abs().mean(1), ideal=(ideal - held).abs().mean(1)),
                      toideal=dict(ls=A(il), cls=A(ic), map=mae(tm, ideal), net=mae(thn, ideal), record=(o - ideal).abs().mean(1)))
    row = {}
    for S in [200, 1000]:
        p = per[S]; fg = torch.where(p['g'], p['cls'], p['map'])
        row[f'S{S}'] = dict(cls_name=cls, net=p['net'].mean().item(), ls=p['ls'].mean().item(), cls=p['cls'].mean().item(), map=p['map'].mean().item(),
                            gated=fg.mean().item(), routed=p['g'].float().mean().item(),
                            map_minus_ls=stat(p['map'] - p['ls']), map_minus_cls=stat(p['map'] - p['cls']), cls_minus_ls=stat(p['cls'] - p['ls']),
                            gated_minus_ls=stat(fg - p['ls']),
                            heldout_mae={k: v.mean().item() for k, v in p['held'].items()},
                            heldout_ls_minus_map=stat(p['held']['ls'] - p['held']['map']), heldout_cls_minus_map=stat(p['held']['cls'] - p['held']['map']),
                            ideal_ls_minus_map=stat(p['toideal']['ls'] - p['toideal']['map']),
                            ideal_mae={k: v.mean().item() for k, v in p['toideal'].items()})
    row['cross'] = dict(map200_minus_ls1000=stat(per[200]['map'] - per[1000]['ls']), map200_minus_cls1000=stat(per[200]['map'] - per[1000]['cls']))
    out[n] = row
    print(f"[hw n={n}] {json.dumps(row)}", flush=True)
json.dump(out, open(OUTF, 'w'), indent=1); print('[dumped]')
