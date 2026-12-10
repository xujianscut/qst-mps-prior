"""fig_scale.pdf: fidelity vs n at S=200. (a) simulation (big_n*_chi2_shallow_S200.json), (b) hardware (hweval.json).
Usage: python fig_scale.py <results_dir> <out_dir>"""
import json, os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
D, OUT = sys.argv[1] + '/', sys.argv[2]
C = {'MAP': '#1f5fa8', 'best classical': '#d1495b', 'LS': '#8c8c8c', 'network': '#e09f3e'}
M = {'MAP': 'o', 'best classical': 's', 'LS': 'D', 'network': '^'}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
NS = [n for n in [6, 8, 10, 16, 24, 32] if os.path.exists(D + f'big_n{n}_chi2_shallow_S200.json')]
assert NS, 'no simulation json'
for k, key in [('MAP', 'map'), ('best classical', None), ('LS', 'ls'), ('network', 'net')]:
    y, e = [], []
    for n in NS:
        d = json.load(open(D + f'big_n{n}_chi2_shallow_S200.json')); t = d['test'][key or d['best_classical']]
        y.append(t['fid']); e.append(0)  # per-state SE not stored for absolute fid; paired SE is in tables
    ax[0].plot(NS, y, marker=M[k], color=C[k], label=k, ms=4, lw=1.2, mfc='white' if k != 'MAP' else C[k])
ax[0].set_xlabel('qubits $n$'); ax[0].set_ylabel('fidelity'); ax[0].set_title('(a) simulation, 200 states', fontsize=9, loc='left')
ax[0].set_xticks(NS); ax[0].set_ylim(0, 1.02)
h = json.load(open(D + 'hweval.json')); HN = [n for n in [6, 10, 16, 24, 32] if str(n) in h]
assert HN, 'no hardware'
for k, key in [('MAP', 'map'), ('best classical', 'cls'), ('LS', 'ls'), ('network', 'net')]:
    y = [h[str(n)]['S200'][key] for n in HN]
    ax[1].plot(HN, y, marker=M[k], color=C[k], label=k, ms=4, lw=1.2, mfc='white' if k != 'MAP' else C[k])
ax[1].set_xlabel('qubits $n$'); ax[1].set_title('(b) ibm_pittsburgh, 30 states, $S=200$', fontsize=9, loc='left')
ax[1].set_xticks(HN); ax[1].set_ylim(0, 1.02)
ax[0].legend(frameon=False, fontsize=8, loc='lower left')
fig.tight_layout(); fig.savefig(OUT + '/fig_scale.pdf'); fig.savefig(OUT + '/fig_scale.png', dpi=130); print('ok', NS, HN)
