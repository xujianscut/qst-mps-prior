# Learned measurement-conditioned priors for matrix-product-state tomography

Code, results and hardware data for the paper *Learned measurement-conditioned priors for
matrix-product-state tomography* (J. Xu, D. Zeng, J. Paisley, Q. Zhao).

A network trained on simulated states maps a fixed local Pauli protocol to MPS cores. Used on its
own it is not reliably more accurate than a tuned least-squares (LS) fit. Used as a prior inside the
likelihood fit (MAP refinement), it improves on tuned LS at every system size and shot budget tested
on two state families, and on the best of the weighted, Gaussian and multinomial likelihood fits on
the circuit family, up to 32 qubits and on IBM hardware. A chi-squared goodness-of-fit test of the
network's estimate falls back to the classical fit when the prior misfits the record.

Naming: the paper calls the baseline LS. Earlier versions called it MLE, and the JSON keys and some
script names still use `mle` for it.

## Layout

| path | contents |
|---|---|
| `experiments/` | the experiments of the paper's main results (MAP refinement, gate, baselines, hardware, cost) |
| `legacy/` | the original pipeline: ablations of the amortized network alone and the unconditional generative prior over cores (see `legacy/README.md`) |
| `results/` | every result JSON the paper's tables and figures are generated from |
| `data/hw_n{6,10,16,24,32}_M30_S1000.npz` | IBM `ibm_pittsburgh` records: 30 states per size, raw bitstrings of the nine settings, 1000 shots per setting (format below) |
| `data/hw_local.npz` | earlier IBM `ibm_aachen` records: 5 states, 63 local Paulis, 4096 shots, with circuit angles and ideal values |
| `paper/` | `gen_tables.py`, `gen_rev_tables.py`, `fig_map.py` and `fig_scale.py`, which regenerate the paper's result tables and the figures for MAP refinement and scaling from `results/` |

## Requirements

Python 3.10, PyTorch 2.5 with CUDA, NumPy, Matplotlib. The hardware acquisition scripts
(`experiments/hardware_sampler.py`, `legacy/hw_local.py`) additionally need `qiskit` and
`qiskit-ibm-runtime` and read an IBM Quantum token from the environment variable `IBM_TOKEN`; it is
never written to disk.

Run everything from the repository root. Scripts write JSON results and network checkpoints to
`$QST_OUT` (default `results/`). `hardware_map.py` reads `$QST_HW` (default `data/hw_local.npz`);
`hardware_eval.py` reads `$QST_HW_DIR` (default `data`).

## Experiments and where they appear

Section numbers refer to the revised manuscript.

| script | paper |
|---|---|
| `amortized.py` | network alone: point fidelity, prior-only and shuffled controls, ensemble intervals (sections 7.1, 7.2 and 7.6) |
| `mle_baselines.py` | LS sweep over restarts and iterations with residual and true-fidelity restart selection, bootstrap and fixed-scale intervals, direct readout from bitstrings, classical shadows (sections 7.2 and 7.6) |
| `map_refine.py` | network, tuned LS, warm start, MAP refinement and family-mean prior on identical records, hyperparameters chosen on a validation set; interval coverage under shift (sections 7.1, 7.3, 7.4 and 7.5) |
| `gate.py` | chi-squared gate: in distribution, under family shift and under shot shift (sections 7.3 to 7.5) |
| `scaling_baselines.py` | weighted and Gaussian likelihood fits, nearest-neighbour prior, n up to 32 and bond dimension 4 by native MPS contraction, gate with the best classical fit as fallback (sections 7.5, 7.7 and 7.9) |
| `multinomial.py` | multinomial likelihood on bitstring records, alone and as the data term of MAP (section 7.7) |
| `euclidean_penalty.py` | Euclidean coordinate penalty in place of the fidelity penalty (section 7.7) |
| `penalty_bond_mismatch.py` | the same comparison when the network outputs bond dimension 2 and the fit uses bond dimension 4 (section 7.7) |
| `family_prior_large.py` | fixed family prior (an MPS fitted to the training family) against MAP with the network prior, n = 16 to 32 (section 7.9, table 7) |
| `simultaneous_coverage.py` | marginal and simultaneous conformal coverage for held-out observables (section 7.6) |
| `design_twins.py` | states that reproduce the measured expectations within shot noise (section 7.8) |
| `hardware_sampler.py` | acquisition of the `ibm_pittsburgh` records with `SamplerV2` (section 7.10) |
| `hardware_eval.py` | all estimators and the gate on those records at 200 and 1000 shots, and the gate on the earlier records (section 7.10) |
| `hardware_eval_extended.py` | MAP against LS and the selected classical fit, MAP on 200 shots against the classical fits on 1000, and agreement of 200-shot reconstructions with the held-out 800 shots (section 7.10, table 8) |
| `hardware_map.py` | network, LS and MAP on the earlier `ibm_aachen` records |
| `cost.py` | per-state compute of the network, LS and MAP |
| `ising_family_scan.py` | diversity, entanglement and gap of candidate disordered Ising families |
| `mps_native.py`, `test_native.py` | native MPS contraction and its check against dense state vectors |
| `summarize.py` | prints a summary of all `rescue_*.json` files |

Typical invocations (one GPU each):

```bash
python experiments/amortized.py     --n 6 --design local --meas indep          # or --meas basis
python experiments/mle_baselines.py --n 6 --design local --meas indep
python experiments/map_refine.py    --n 10 --shots 50 --latency 0              # --family tfim for the Ising family
python experiments/gate.py          --n 10 --shots 200
python experiments/scaling_baselines.py --n 16 --shots 200                     # the paper's n=32 run uses --banks 20000
python experiments/scaling_baselines.py --n 10 --chi 4 --family deep2 --shots 200
python experiments/multinomial.py   --n 6
python experiments/hardware_eval.py 6,10,16,24,32
python experiments/hardware_eval_extended.py 6,10,16,24,32
python experiments/family_prior_large.py --n 16 --shots 200          # also --n 16 --shots 50, --n 24, --n 32, --n 10
python experiments/penalty_bond_mismatch.py --n 10                   # and --n 16
mkdir -p out
python paper/gen_tables.py results out && python paper/gen_rev_tables.py results out
python paper/fig_map.py results out/fig_map.pdf && python paper/fig_scale.py results out
```

Network checkpoints are not included; they are created on first use:

* `map_refine.py` trains the networks at n = 6, 8, 10 and must run first for `gate.py`, `euclidean_penalty.py`,
  `simultaneous_coverage.py` and `design_twins.py` (`--meas basis` for `multinomial.py`).
* `scaling_baselines.py` reuses those networks when they exist and trains the others.
* `hardware_eval.py` and `hardware_eval_extended.py` need both the networks and the
  `big_n{n}_chi2_shallow_S200.json` files for its sizes. The classical fits in them are averaged over five random
  initializations.
* `family_prior_large.py` and `penalty_bond_mismatch.py` reuse the networks and the validation selections of
  `scaling_baselines.py` and recompute LS, the selected classical fit and MAP on the same records, so their rows
  are paired with table 7.

Result files are named `rescue_n{n}_{design}_S{shots}[_basis][_seed{k}][_tfim].json` (MAP study),
`gate_chi2_n{n}_S{shots}_q0.9[_tfim].json`, `cond_*.json` (network alone), `mle_*.json` (LS study),
`big_n{n}_chi{chi}_{family}_S{shots}.json` (stronger baselines, scaling and shifts; the `_logfid` file is the
per-site loss variant), `lik_*.json` (multinomial), `ridge.json` (Euclidean penalty), `simul.json`
(simultaneous coverage), `twin_*.json` (design twins), `hweval.json` and `hweval2.json` (hardware),
`fam_big_*.json` (family prior at larger n) and `chimis_*.json` (penalty under bond-dimension mismatch).

## Format of the `ibm_pittsburgh` records

Each `data/hw_n{n}_M30_S1000.npz` holds `bits` (uint8, shape states x 9 settings x 1000 shots x n, qubit 0
first), `settings` (9 x n, basis per qubit, 1 = X, 2 = Y, 3 = Z), `th1` and `th2` (angles of the two R_y layers,
states x n), `layout` (physical qubits), `backend` and `job`. The circuit is R_y(th1), a CNOT ladder, R_y(th2)
on |0...0>. No error mitigation or readout correction was applied.

## Measurement models

* `indep`: each design observable carries independent Gaussian noise of variance (1 - <P>^2)/S.
* `basis`: the nine qubit-wise settings (qubit q in basis a if q is even, c if odd, (a, c) in {X, Y, Z}^2)
  are simulated, S bitstrings are sampled per setting, and every design observable is estimated from
  the bitstrings of all settings that cover it, as on hardware.

The copy budget of the default `local` design is 9S for every n.

## License

MIT, see `LICENSE`.
