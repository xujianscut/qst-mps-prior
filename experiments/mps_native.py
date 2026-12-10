"""Native MPS pipeline (no 2^n vectors) for the family generation as MPS by exact gate
application, Pauli expectations and overlaps by transfer matrices with per-site rescaling (no underflow at
large n). Core layout identical to common.Sys (split_cores / THETA), so the same CondDrop network applies."""
import numpy as np, torch

cdt = torch.complex64


def _pauli(dev):
    I2 = torch.eye(2, dtype=cdt, device=dev)
    X = torch.tensor([[0, 1], [1, 0]], dtype=cdt, device=dev)
    Y = torch.tensor([[0, -1j], [1j, 0]], dtype=cdt, device=dev)
    Z = torch.tensor([[1, 0], [0, -1]], dtype=cdt, device=dev)
    return torch.stack([I2, X, Y, Z])


class MPSSys:
    def __init__(s, n, dev, chi=2, shots=200):
        s.n, s.dev, s.chi, s.shots = n, dev, chi, shots
        s.bonds = [min(chi, 2 ** min(k, n - k, 30)) for k in range(n + 1)]
        s.shapes = [(s.bonds[k], 2, s.bonds[k + 1]) for k in range(n)]
        sizes = [int(np.prod(x)) for x in s.shapes]
        s.off = np.cumsum([0] + sizes)
        s.THETA = 2 * int(s.off[-1])
        s.P = _pauli(dev)

    # ---------- designs (identical to common.Sys) ----------
    def design(s, kind):
        n = s.n; seen = set(); out = []
        def add(v):
            t = tuple(v)
            if any(t) and t not in seen: seen.add(t); out.append(list(v))
        for q in range(n):
            for p in [1, 2, 3]:
                v = [0] * n; v[q] = p; add(v)
        if kind in ('local', 'local3'):
            for q in range(n - 1):
                for p1 in [1, 2, 3]:
                    for p2 in [1, 2, 3]:
                        v = [0] * n; v[q] = p1; v[q + 1] = p2; add(v)
        if kind == 'local3':
            for a in range(n - 2):
                for combo in np.ndindex(4, 4, 4):
                    if all(c == 0 for c in combo): continue
                    v = [0] * n
                    for wq, c in zip([a, a + 1, a + 2], combo): v[wq] = c
                    add(v)
        return out

    def obs_held(s):
        n = s.n; out = []
        for i in range(n):
            for j in range(i + 2, n):
                v = [0] * n; v[i] = 3; v[j] = 3; out.append(v)
        for i in range(n - 2):
            for p in [3, 1]:
                v = [0] * n; v[i] = v[i + 1] = v[i + 2] = p; out.append(v)
        return out

    def ops(s, idxs):
        """(k,n) Pauli indices -> (n,k,2,2) operator tensor, plus the identity string prepended (row 0)."""
        t = torch.as_tensor(idxs, device=s.dev).long()
        t = torch.cat([torch.zeros(1, s.n, dtype=torch.long, device=s.dev), t], 0)
        return s.P[t].permute(1, 0, 2, 3).contiguous()  # (n,k+1,2,2)

    # ---------- cores ----------
    def split_cores(s, th):
        b = th.shape[0]; c = torch.complex(th[:, :s.THETA // 2], th[:, s.THETA // 2:])
        return [c[:, s.off[k]:s.off[k + 1]].reshape(b, *s.shapes[k]) for k in range(s.n)]

    def cores_to_th(s, cs):
        c = torch.cat([x.reshape(x.shape[0], -1) for x in cs], 1)
        return torch.cat([c.real, c.imag], 1)

    # ---------- contractions ----------
    def expect_cs(s, cs, OPS):
        """<psi|P_j|psi>/<psi|psi> for all strings in OPS (row 0 must be identity). Returns (b,k)."""
        b = cs[0].shape[0]; K = OPS.shape[1]
        L = torch.ones(b, K, 1, 1, dtype=cdt, device=s.dev)
        for q in range(s.n):
            A = cs[q]
            OA = torch.einsum('kst,bltr->bklsr', OPS[q], A)
            L = torch.einsum('bkac,basr,bkcsu->bkru', L, A.conj(), OA)
            sc = L[:, :1].abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-30)
            L = L / sc
        L = L[..., 0, 0]
        return (L[:, 1:] / L[:, :1]).real

    def expect(s, th, OPS):
        return s.expect_cs(s.split_cores(th), OPS)

    def _ov(s, ca, cb):
        """returns log|<a|b>| (b,) and the complex phase-normalized value; with rescaling."""
        b = ca[0].shape[0]
        L = torch.ones(b, 1, 1, dtype=cdt, device=s.dev); logs = torch.zeros(b, device=s.dev)
        for q in range(s.n):
            L = torch.einsum('bac,basr,bcsu->bru', L, ca[q].conj(), cb[q])
            sc = L.abs().amax(dim=(1, 2)).clamp_min(1e-30)
            L = L / sc.view(-1, 1, 1); logs = logs + torch.log(sc)
        return logs + torch.log(L[:, 0, 0].abs().clamp_min(1e-30))

    def fid_cs(s, ca, cb):
        return torch.exp(2 * s._ov(ca, cb) - s._ov(ca, ca) - s._ov(cb, cb))

    def logfid(s, tha, thb):
        ca, cb = s.split_cores(tha), s.split_cores(thb)
        return 2 * s._ov(ca, cb) - s._ov(ca, ca) - s._ov(cb, cb)

    def fid(s, tha, thb):
        return s.fid_cs(s.split_cores(tha), s.split_cores(thb))

    # ---------- dense (validation only, small n) ----------
    def to_dense(s, cs):
        b = cs[0].shape[0]; psi = cs[0].reshape(b, 2, cs[0].shape[-1])
        for k in range(1, s.n):
            psi = torch.einsum('bar,brjs->bajs', psi, cs[k]).reshape(b, 2 ** (k + 1), cs[k].shape[-1])
        psi = psi.reshape(b, -1); return psi / psi.norm(dim=1, keepdim=True)

    # ---------- state families as MPS ----------
    def _ry(s, ang):
        c = torch.cos(ang / 2).to(cdt); sn = torch.sin(ang / 2).to(cdt)
        return torch.stack([torch.stack([c, -sn], -1), torch.stack([sn, c], -1)], -2)  # (b,2,2)

    def _apply1(s, A, U):
        return torch.einsum('bst,bltr->blsr', U, A)

    def _apply2(s, cs, q, G, keep):
        """two-site gate G (4,4) on sites q,q+1; SVD truncation to `keep` (zero-padded)."""
        A, B = cs[q], cs[q + 1]; b, l = A.shape[0], A.shape[1]; r = B.shape[-1]
        T = torch.einsum('bisk,bktr->bistr', A, B).reshape(b, l, 4, r)
        T = torch.einsum('uv,blvr->blur', G, T).reshape(b, l, 2, 2, r).reshape(b, l * 2, 2 * r)
        U, Sv, Vh = torch.linalg.svd(T, full_matrices=False)
        m = Sv.shape[1]; kk = min(keep, m)
        U = U[:, :, :kk]; SV = (Sv[:, :kk].to(cdt).unsqueeze(-1) * Vh[:, :kk])
        if kk < keep:
            U = torch.cat([U, torch.zeros(b, l * 2, keep - kk, dtype=cdt, device=s.dev)], 2)
            SV = torch.cat([SV, torch.zeros(b, keep - kk, 2 * r, dtype=cdt, device=s.dev)], 1)
        cs[q] = U.reshape(b, l, 2, keep); cs[q + 1] = SV.reshape(b, keep, 2, r)
        return cs

    def _cnot(s):
        G = torch.zeros(4, 4, dtype=cdt, device=s.dev)
        G[0, 0] = G[1, 1] = G[2, 3] = G[3, 2] = 1
        return G

    def circuit(s, th_layers, ladders, chi_build):
        """|0..0> -> Ry(th_layers[0]) -> [CNOT ladder -> Ry(th_layers[i])] ... ; bond dims capped at chi_build."""
        b = th_layers[0].shape[0]; n = s.n
        e0 = torch.zeros(b, 1, 2, 1, dtype=cdt, device=s.dev); e0[:, 0, 0, 0] = 1
        cs = [e0.clone() for _ in range(n)]
        for q in range(n): cs[q] = s._apply1(cs[q], s._ry(th_layers[0][:, q]))
        G = s._cnot()
        for li in range(ladders):
            for q in range(n - 1):
                keep = min(chi_build, 2 ** min(q + 1, n - q - 1, 30))
                cs = s._apply2(cs, q, G, keep)
            for q in range(n): cs[q] = s._apply1(cs[q], s._ry(th_layers[li + 1][:, q]))
        return cs

    def pad_to_shapes(s, cs):
        out = []
        for k, A in enumerate(cs):
            b, l, d, r = A.shape; L, _, R = s.shapes[k]
            assert l <= L and r <= R, (k, A.shape, s.shapes[k])
            Z = torch.zeros(b, L, d, R, dtype=cdt, device=s.dev); Z[:, :l, :, :r] = A; out.append(Z)
        return out

    def _angles(s, b, seed, spread, nl):
        g = torch.Generator(device=s.dev).manual_seed(seed)
        th = [np.pi / 2 + spread * torch.randn(b, s.n, generator=g, device=s.dev)]
        for _ in range(nl - 1): th.append(spread * torch.randn(b, s.n, generator=g, device=s.dev))
        return th

    def family(s, name, b, seed, spread=0.6, chunk=4096):
        """Angle stream identical to common.Sys.shallow (one generator, randn(b,n) per layer)."""
        nl, lad, cb = (2, 1, 2) if name == 'shallow' else (3, 2, 4)
        th = s._angles(b, seed, spread, nl); parts = []
        for c0 in range(0, b, chunk):
            parts.append(s.pad_to_shapes(s.circuit([t[c0:c0 + chunk] for t in th], lad, cb)))
        return s.cores_to_th([torch.cat([p[k] for p in parts]) for k in range(s.n)])

    def measure(s, th_true, OPS, gen, shots=None):
        S = s.shots if shots is None else shots
        te = s.expect(th_true, OPS)
        sd = torch.sqrt(((1 - te ** 2).clamp_min(0)) / S)
        return te + sd * torch.randn(te.shape, device=s.dev, generator=gen)
