"""new IBM hardware run with the paper's own measurement protocol.
For each n, M family states (shallow circuit, spread 0.6, angles from numpy seed 2028+n, disjoint from all
simulation seeds) are prepared; each is measured in the 9 qubit-wise settings of the local design (qubit q in
basis a if q even, c if q odd, (a,c) in {X,Y,Z}^2) with SHOTS bitstrings per setting, using SamplerV2 (no error
mitigation). Raw bitstrings are stored (uint8, qubit 0 first) so any S <= SHOTS can be subsampled.
Token from env IBM_TOKEN only."""
import os, sys, json, numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

NS = [int(x) for x in sys.argv[1].split(',')]; M = int(sys.argv[2]); SHOTS = int(sys.argv[3]); BK = sys.argv[4] if len(sys.argv) > 4 else None
OUT = os.environ.get('QST_HW_DIR', 'data') + '/'; os.makedirs(OUT, exist_ok=True)
svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=os.environ["IBM_TOKEN"])
if BK is None:
    cands = [b for b in svc.backends(operational=True, simulator=False) if b.num_qubits >= max(NS)]
    bk = min(cands, key=lambda b: b.status().pending_jobs)
else:
    bk = svc.backend(BK)
print(f"[hw] backend {bk.name} pending {bk.status().pending_jobs}", flush=True)
SETTINGS = [[a if q % 2 == 0 else c for q in range(64)] for a in [1, 2, 3] for c in [1, 2, 3]]


def circ(n, a1, a2, st):
    qc = QuantumCircuit(n)
    for q in range(n): qc.ry(float(a1[q]), q)
    for q in range(n - 1): qc.cx(q, q + 1)
    for q in range(n): qc.ry(float(a2[q]), q)
    for q in range(n):
        if st[q] == 1: qc.h(q)
        elif st[q] == 2: qc.sdg(q); qc.h(q)
    qc.measure_all()
    return qc


for n in NS:
    rng = np.random.default_rng(2028 + n)
    TH1 = np.pi / 2 + 0.6 * rng.standard_normal((M, n)); TH2 = 0.6 * rng.standard_normal((M, n))
    circs = [circ(n, TH1[m], TH2[m], SETTINGS[s]) for m in range(M) for s in range(9)]
    # one layout for all circuits of this n (same chain), chosen by the transpiler on the first circuit
    t0 = transpile(circs[0], bk, optimization_level=2)
    phys = list(t0.layout.initial_index_layout(filter_ancillas=True))
    tc = transpile(circs, bk, optimization_level=2, initial_layout=phys)
    sam = SamplerV2(mode=bk); job = sam.run(tc, shots=SHOTS)
    print(f"[hw] n={n}: {len(tc)} circuits, job {job.job_id()}, layout {phys}", flush=True)
    res = job.result()
    bits = np.zeros((M, 9, SHOTS, n), dtype=np.uint8)
    for i in range(len(tc)):
        m, s = divmod(i, 9)
        bs = res[i].data.meas.get_bitstrings()  # qiskit: qubit 0 is the rightmost character
        arr = np.array([[int(ch) for ch in b[::-1]] for b in bs], dtype=np.uint8)
        bits[m, s] = arr
    np.savez_compressed(OUT + f'hw_n{n}_M{M}_S{SHOTS}.npz', th1=TH1, th2=TH2, bits=bits, settings=np.array([st[:n] for st in SETTINGS]),
                        backend=bk.name, job=job.job_id(), layout=np.array(phys))
    print(f"[hw] n={n} saved", flush=True)
print("[hw] ALLDONE", flush=True)
