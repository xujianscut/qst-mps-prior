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
    cells = cells[:3] + ['--'] + cells[3:]  # aligned: LS, WLS, likelihood column = MN, no NN prior, MAP, MAP with likelihood = MAP-MN
    lik.append(f"{n} & 200 & " + ' & '.join(cells) + f" & ${t['mapmn']['d_cls']:+.3f}\\,({t['mapmn']['se']*1e3:.1f})$ & {t['mapmn']['win']*100:.0f}\\% \\\\")
tab = r"""\begin{table}[tbp]
\caption{Stronger classical baselines (shallow family, \texttt{local} design, $200$ test states, all
hyperparameters chosen on validation data). Upper block, independent measurement model: LS; the
variance-weighted fit (WLS); the exact Gaussian likelihood (NLL), each the better of the direct and two-stage
versions on validation; MAP refinement with the nearest training state in measurement space as prior
(``NN prior'', bank of $2\times10^5$); MAP refinement with the residual $R$ and with the NLL data term. The last
two columns compare MAP with the best classical fit chosen on validation: paired difference with its standard
error in units of $10^{-3}$, and the fraction of states on which MAP is better; the best classical fit is the
variance-weighted one (WLS) in every configuration. Lower block, bitstring model, same columns with the
multinomial likelihood (MN), which uses the full outcome histograms, in place of NLL: MN is the best classical
fit, MAP-MN uses it as data term, and the last two columns compare MAP-MN with MN; the NN prior was not run.}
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
$n$ & $S$ & LS & WLS & MN & & MAP & MAP-MN & MAP-MN$-$MN (SE) & wins \\
\midrule
""" + '\n'.join(lik) + r"""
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
    ff = D + f'fam_big_n{n}_{tag}.json'; fp = f3(J('fam_big_n' + n + '_' + tag + '.json')['fid']['fam']) if os.path.exists(ff) else '--'
    rows.append(f"{n} & {chi} & {fam.replace('shallow','shallow')} & {S} & {lg['t_train_s']/60:.0f} & "
                f"{f3(t['net']['fid'])} & {f3(t['ls']['fid'])} & {f3(t[c]['fid'])}$^{{\\mathrm{{{'W2' if c.endswith('2') else 'W'}}}}}$ & {fp} & \\textbf{{{f3(t['map']['fid'])}}} & {f3(t['gated']['fid'])} & "
                f"${t['map']['d_cls']:+.3f}\\,({t['map']['se_cls']*1e3:.0f})$ & {t['map']['win_cls']*100:.0f}\\% & {ms['classical']:.0f} / {ms['map']:.0f} \\\\")
tab = r"""\begin{table}[tbp]
\caption{Larger systems and bond dimension $4$ with native MPS contraction. Records are simulated with the
independent Gaussian measurement model of section~\ref{sec:setting}, $S$ shots per setting of the
\texttt{local} design; $200$ test states, hyperparameters and gate threshold chosen on $200$ validation states.
Columns: training time of the network in minutes on one A6000 (parameter counts are given in the text); fidelity
of the network; LS; the best classical fit among LS (direct), WLS and NLL (each direct or two-stage, as in
table~\ref{tab:baselines}), which is the variance-weighted fit in every row (W direct, W2 two-stage);
MAP with the fixed family prior of section~\ref{sec:scale} (fam., shallow family only); MAP; the gated
estimator; MAP minus the best classical fit with its standard error ($10^{-3}$) and win rate; compute per state
in milliseconds for the selected classical fit and for MAP (batches of $200$, shared GPU).}
\label{tab:scale}
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{rrlrrccccccccc}
\toprule
$n$ & $\chi$ & family & $S$ & train & network & LS & best cl. & fam. & MAP & gated & MAP$-$best (SE) & wins & ms \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(OUT + '/tab_scale.tex', 'w').write(tab)

# ---------------- hardware ----------------
h = need('hweval.json'); h2 = need('hweval2.json'); rows = []
for n in ['6', '10', '16', '24', '32']:
    assert n in h and n in h2, f'hw {n}'
    for i, S in enumerate(['S200', 'S1000']):
        r = h[n][S]; r2 = h2[n][S]; lead = (r'\multirow{2}{*}{%s}' % n) if i == 0 else ''
        assert abs(r['map'] - r2['map']) < 1e-6 and abs(r['cls'] - r2['cls']) < 1e-6
        ml, mc = r2['map_minus_ls'], r2['map_minus_cls']
        tagc = 'W2' if r2['cls_name'].endswith('2') else 'W'
        rows.append(f"{lead} & {S[1:]} & {r['hw_minus_ideal']:.3f} & {f3(r['net'])} & {f3(r['ls'])} & {f3(r['cls'])}$^{{\\mathrm{{{tagc}}}}}$ & \\textbf{{{f3(r['map'])}}} & {f3(r['gated'])} & "
                    f"{r['routed']*100:.0f}\\% & ${ml['mean']:+.3f}\\,({ml['se']*1e3:.0f})$ & {ml['wins']*100:.0f}\\% & ${mc['mean']:+.3f}\\,({mc['se']*1e3:.0f})$ & {mc['wins']*100:.0f}\\% \\\\")
    rows.append(r'\midrule')
rows = rows[:-1]
tab = r"""\begin{table}[tbp]
\caption{IBM \texttt{ibm\_pittsburgh}, $30$ family states per $n$, nine settings, records from the first $S$
shots of each setting. Networks trained in simulation at $S=200$; hyperparameters and gate threshold from
simulated validation data. Mean absolute difference between the record and the ideal expectation values;
fidelity to the ideal circuit output of the network, LS, the classical fit selected on simulated validation
(the variance-weighted fit WLS at every $n$; W2 two-stage, W direct), MAP and the gated estimator; LS and WLS
are averaged over five random initializations. Fraction of states routed to WLS by the gate; MAP minus LS and
MAP minus WLS, paired over states (standard error in $10^{-3}$), with win rates.}
\label{tab:hw}
\centering
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{rrcccccccrcrc}
\toprule
$n$ & $S$ & $|\bm o-\bm o_{\mathrm{ideal}}|$ & network & LS & WLS & MAP & gated & to cl. & MAP$-$LS (SE) & wins & MAP$-$WLS (SE) & wins \\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(OUT + '/tab_hw.tex', 'w').write(tab)
print('ok')
