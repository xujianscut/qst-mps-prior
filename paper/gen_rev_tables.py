"""Generate tab_baselines.tex, tab_scale.tex, tab_hw.tex from the result JSONs.
Usage: python gen_rev_tables.py <results_dir> <out_dir>"""
import json, os, sys
D, OUT = sys.argv[1] + '/', sys.argv[2]
J = lambda f: json.load(open(D + f))
def need(f):
    assert os.path.exists(D + f), f'missing {f}'; return J(f)
f3 = lambda x: f'{x:.3f}'
def pick(sel, a, b):  # better of two variants on validation
    return a if sel[a][2] >= sel[b][2] else b

# ---------------- baselines ----------------
rows = []
for n in [6, 8, 10]:
    for i, S in enumerate([20, 50, 100, 200]):
        d = need(f'big_n{n}_chi2_shallow_S{S}.json'); t = d['test']; sel = d['sel']; c = d['best_classical']
        w = pick(sel, 'wls', 'wls2'); l = pick(sel, 'nll', 'nll2')
        vals = [t['ls']['fid'], t[w]['fid'], t[l]['fid'], t['nnmap200000']['fid'], t['map']['fid'], t['mapnll']['fid']]
        best = max(vals)
        cells = [(r'\textbf{%s}' % f3(v) if abs(v - best) < 5e-4 else f3(v)) for v in vals]
        lead = (r'\multirow{4}{*}{%d}' % n) if i == 0 else ''
        rows.append(f"{lead} & {S} & " + ' & '.join(cells) +
                    f" & ${t['map']['d_cls']:+.3f}\\,({t['map']['se_cls']*1e3:.0f})$ & {t['map']['win_cls']*100:.0f}\\% \\\\")
    rows.append(r'\midrule')
rows = rows[:-1]
lik = []
for n in [6, 10]:
    d = need(f'lik_n{n}_S200.json'); t = d['test']; sel = d['sel']; m = pick(sel, 'mn', 'mn2'); w = pick(sel, 'wls', 'wls2')
    vals = [t['ls']['fid'], t[w]['fid'], t[m]['fid'], t['map']['fid'], t['mapmn']['fid']]; best = max(vals)
    cells = [(r'\textbf{%s}' % f3(v) if abs(v - best) < 5e-4 else f3(v)) for v in vals]
    lik.append(f"{n} & 200 & " + ' & '.join(cells) + f" & ${t['mapmn']['d_cls']:+.3f}\\,({t['mapmn']['se']*1e3:.1f})$ & {t['mapmn']['win']*100:.0f}\\% \\\\")
tab = r"""\begin{table}[tbp]
\caption{Stronger classical baselines (shallow family, \texttt{local} design, $200$ test states, all
hyperparameters chosen on validation data). Upper block, independent measurement model: LS; the
variance-weighted fit (WLS); the exact Gaussian likelihood (NLL), each the better of the direct and two-stage
versions on validation; MAP refinement with the nearest training state in measurement space as prior
(``NN prior'', bank of $2\times10^5$); MAP refinement with the residual $R$ and with the NLL data term. The last
two columns compare MAP with the best classical fit chosen on validation: paired difference with its standard
error in units of $10^{-3}$, and the fraction of states on which MAP is better. Lower block, bitstring model:
the multinomial likelihood (MN) uses the full outcome histograms, and MAP-MN uses it as data term; the
difference is MAP-MN against the best classical fit (MN).}
\label{tab:baselines}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rrcccccccc}
\toprule
\multicolumn{10}{l}{\emph{independent model}}\\
$n$ & $S$ & LS & WLS & NLL & NN prior & MAP & MAP-NLL & MAP$-$best (SE) & wins \\
\midrule
""" + '\n'.join(rows) + r"""
\midrule
\multicolumn{10}{l}{\emph{bitstring model}}\\
$n$ & $S$ & LS & WLS & MN & MAP & MAP-MN & & MAP-MN$-$MN (SE) & wins \\
\midrule
""" + '\n'.join(l.replace(' & $', ' & & $', 1) for l in lik) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(OUT + '/tab_baselines.tex', 'w').write(tab)

# ---------------- scale ----------------
cfgs = [('16', 'chi2_shallow_S200', 2, 200, 'shallow'), ('16', 'chi2_shallow_S50', 2, 50, 'shallow'),
        ('24', 'chi2_shallow_S200', 2, 200, 'shallow'), ('32', 'chi2_shallow_S200', 2, 200, 'shallow'),
        ('10', 'chi4_deep2_S200', 4, 200, '\\texttt{deep2}'), ('16', 'chi4_deep2_S200', 4, 200, '\\texttt{deep2}')]
rows = []
for n, tag, chi, S, fam in cfgs:
    f = f'big_n{n}_{tag}.json'
    if not os.path.exists(D + f): print('skip', f); continue
    d = J(f); t = d['test']; c = d['best_classical']; lg = d['log']; ms = d['ms_per_state']
    rows.append(f"{n} & {chi} & {fam.replace('shallow','shallow')} & {S} & {lg['net_params']/1e6:.2f} & {lg['t_train_s']/60:.0f} & "
                f"{f3(t['net']['fid'])} & {f3(t['ls']['fid'])} & {f3(t[c]['fid'])} & \\textbf{{{f3(t['map']['fid'])}}} & {f3(t['gated']['fid'])} & "
                f"${t['map']['d_cls']:+.3f}\\,({t['map']['se_cls']*1e3:.0f})$ & {t['map']['win_cls']*100:.0f}\\% & {ms['classical']:.0f} / {ms['map']:.0f} \\\\")
tab = r"""\begin{table}[tbp]
\caption{Larger systems and bond dimension $4$ with native MPS contraction ($200$ test states, hyperparameters
and gate threshold chosen on $200$ validation states). Parameters of the network in millions and its training
time in minutes on one A6000; fidelity of the network, LS, the best classical fit, MAP and the gated estimator;
MAP minus the best classical fit with its standard error ($10^{-3}$) and win rate; compute per state in
milliseconds for the selected classical fit and for MAP (batches of $200$, shared GPU).}
\label{tab:scale}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{rrlrrrcccccccc}
\toprule
$n$ & $\chi$ & family & $S$ & params & train & network & LS & best cl. & MAP & gated & MAP$-$best (SE) & wins & ms \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(OUT + '/tab_scale.tex', 'w').write(tab)

# ---------------- hardware ----------------
h = need('hweval.json'); rows = []
for n in ['6', '10', '16', '24', '32']:
    if n not in h: print('skip hw', n); continue
    for i, S in enumerate(['S200', 'S1000']):
        r = h[n][S]; lead = (r'\multirow{2}{*}{%s}' % n) if i == 0 else ''
        rows.append(f"{lead} & {S[1:]} & {r['hw_minus_ideal']:.3f} & {f3(r['net'])} & {f3(r['ls'])} & {f3(r['cls'])} & \\textbf{{{f3(r['map'])}}} & {f3(r['gated'])} & "
                    f"{r['routed']*100:.0f}\\% & ${r['map_minus_cls']:+.3f}\\,({r['se']*1e3:.0f})$ & {r['map_wins']*100:.0f}\\% \\\\")
    rows.append(r'\midrule')
rows = rows[:-1]
tab = r"""\begin{table}[tbp]
\caption{IBM \texttt{ibm\_pittsburgh}, $30$ family states per $n$, nine settings, records from the first $S$
shots of each setting. Networks trained in simulation at $S=200$; hyperparameters and gate threshold from
simulated validation data. Mean absolute difference between the record and the ideal expectation values;
fidelity to the ideal circuit output of the network, LS, the best classical fit (both averaged over five random
initializations), MAP and the gated estimator; fraction of states routed to the classical fit; MAP minus the
best classical fit (standard error in $10^{-3}$) and win rate.}
\label{tab:hw}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{rrcccccccrc}
\toprule
$n$ & $S$ & $|\bm o-\bm o_{\mathrm{ideal}}|$ & network & LS & best cl. & MAP & gated & to cl. & MAP$-$best (SE) & wins \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(OUT + '/tab_hw.tex', 'w').write(tab)
print('ok')
