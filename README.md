# Quantum Canary

[![arXiv](https://img.shields.io/badge/arXiv-2612.48607-b31b1b.svg)](https://arxiv.org/pdf/2612.48607) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23994666.svg)](https://doi.org/10.5281/zenodo.23994666) [![PyPI Downloads](https://static.pepy.tech/personalized-badge/quantum-canary?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/quantum-canary) [![Python Version](https://img.shields.io/badge/python-3.10%2B-violet.svg)](https://www.python.org/) [![PyPI Version](https://img.shields.io/pypi/v/quantum-canary.svg)](https://pypi.org/project/quantum-canary/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/singh-kishu257/quantum-canary/blob/main/demo.ipynb) [![Qiskit](https://img.shields.io/badge/Qiskit-Compatible-6929C4.svg)](https://www.ibm.com/quantum/qiskit)

Quantum Canary is a parallel, information efficient characterization framework for qubit coherence, frequency offset, and gate error with calibrated uncertainties and drift detection.
Checks for IBM superconducting hardware, and gate-error checks for IonQ trapped ions.

1. **Before your job**: check the qubits you will use.
2. **Your jobs**: run as normal, without Canary interrupting.
3. **Between jobs**, if you want: check again as often as you like (most
   useful in long workflows).
4. **After**: check again and compare. If a qubit changed, results that
   depend on that qubit may be inaccurate.
5. Demonstrated **15 seconds** to characterize 154 operational qubits of
   a full IBM Heron r2 chip and **32 Minutes** for 10 ions on IonQ Forte-1.
6. Scales **per qubit groups**, not per qubit. Execution per group happens in parallel.

Each check is its own short job consisting of 74 circuits per qubit for a total
of **8,640** shots per qubit. Each check characterizes critical qubit properties:
T1, T2 (echo), T2\* (Ramsey), the qubit's frequency offset Δω and
its single-qubit gate error (randomized benchmarking: 60 random Clifford
sequences, error per pulse). Analysis includes error bars and a check that the fits can be
trusted. Qubits are probed in at most two parallel groups, never two
neighbours in the same circuit, so checking more qubits costs little extra
QPU time.

## Install

```bash
pip install quantum-canary
```

Python 3.10 or newer. From a clone of this repository: `pip install -e .`.

## Use

```python
import quantum_canary as canary
from qiskit_ibm_runtime import QiskitRuntimeService

backend = QiskitRuntimeService().backend("ibm_kingston")

before = canary.check(backend, [13, 14])     # one short job
before.print()                               # numbers, fit, health, DD/frame advice
before[13].t1, before[13].t2_star, before[13].health

# ... run your jobs ...

after = canary.check(backend, [13, 14])
d = canary.compare(before, after)
d.print()
d.changed                                    # qubits that moved beyond their error bars, Holm corrected
```

To check between jobs, as often as you like:

```python
mon = canary.Monitor(backend, [13, 14])
mon.check()                    # baseline
for batch in my_batches:
    sampler.run(batch).result()            # your job, untouched
    mon.check()                            # a few seconds of QPU time (SC)
    if mon.changed:                        # moved since the baseline?
        ...                                # re-check, re-learn mitigation or move qubits
mon.print()                    # every check against the baseline
mon.save("checks/")
```

Checking many times raises the chance of a false alarm, so `Monitor` (and
`compare` with more than two files on the command line) raises the |z| limit
with the number of checks: the chance of any false alarm over the whole
workflow stays that of a single comparison.

Results can be saved and reloaded: `before.save("before.json")`,
`canary.load("before.json")`. No hardware at all: `canary.simulate(3)`.

Import the package as `canary` (Qiskit code usually uses `qc` for a circuit).

No IBM account yet? Use a fake backend with real device calibration, which
runs locally:

```python
from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
backend = FakeProviderForBackendV2().backend("fake_fez")
```

From the terminal:

```bash
quantum-canary                                           # commands, examples, credentials
quantum-canary check ibm_kingston 13,14                  # IBM hardware
quantum-canary check fake_fez 13,14                      # local, no account
quantum-canary check ibm_kingston 13,14 --json before.json
quantum-canary compare before.json after.json            # what changed
quantum-canary compare c0.json c1.json c2.json           # every check vs the first
```

`check` prints each qubit's T1, T2, T2\*, frequency offset and gate error with
error bars, a **fit** column (each probe's χ²/dof against its limit: whether
the numbers can be trusted) and the health verdict with its reason.

## Credentials

Quantum Canary stores no secrets and searches for none. It uses the same lookup as
the vendors' libraries:

- **IBM:** the account saved once with
  `QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...", instance="...")`
  (kept in `~/.qiskit/qiskit-ibm.json`, outside your project), or the
  `QISKIT_IBM_TOKEN` and `QISKIT_IBM_INSTANCE` environment variables.
- **IonQ** (an API key only; there is no instance or CRN): the `IONQ_API_KEY`
  environment variable.
- **A secret kept in a file** is used only when you name the file, in Python,
  `canary.credentials.ibm_service("ibm_api_token.txt", "ibm_crn_instance.txt")` and
  `canary.credentials.ionq_provider("ionq_api_token.txt")`, or on the command line,
  `--ibm-token-file`, `--ibm-instance-file` and `--ionq-token-file`. The file is read
  once and handed to the vendor's constructor; it is never printed, logged, exported
  or saved in a Report. Keep such files out of version control (add them to `.gitignore`).

## What the answers mean

- **GREEN**: every probe's fit converged and passed its χ²/dof limit, and T2\*
  is within 20% of T2.
- **YELLOW**: a probe's χ²/dof is over its limit (that probe's numbers may be
  wrong), or T2\* and T2 differ by more than 20% (slow frequency noise). The
  report says which.
- **RED**: a fit did not converge. Generally try to avoid using such uncertain
  qubits in your workflows, and try to re-characterize if feasible. 
- On simulated qubits that follow the model exactly, each probe goes over its
  limit about 1% of the time (randomized benchmarking about 2.5%), and a qubit
  comes out YELLOW about 9% of the time: a little over half from a fit, the
  rest from the T2\*/T2 rule, which estimation noise alone can trip.
- The verdict describes the measurement, not how good the qubit is: a qubit
  with a short T1 that is measured cleanly is GREEN. Read the numbers for that.
- **Dynamical decoupling** is recommended for a qubit when T2\*/T2 < 0.8
  (slow frequency noise that decoupling refocuses). Turn it on in your
  sampler with `dynamical_decoupling.enable = True`.
- **Frequency offset**: when |Δω|·T2\* > 1 rad the qubit's offset turns a
  large phase while it sits idle. A steady offset is best removed with a
  virtual-Z frame update or a frequency recalibration; DD helps only if it
  drifts.
- **at bound** in the fit column means a fit stopped at its allowed limit
  (for example T2 = 2·T1), so that value's error bar is not reliable.
- **Drift** is a two-sample z-test on each parameter, Holm-corrected across
  the qubit's four parameters (T1, T2, Δω and gate error; T2\* feeds the
  health verdict instead), at |z| > 2 (raised for repeated checks).
- Canary measures each qubit with its neighbours idle in |0⟩, the usual
  characterisation condition.

## IonQ

`canary.check` works on IonQ too: pass a qiskit-ionq backend
(`IonQProvider(key).get_backend("qpu.forte-1", gateset="native")`) and a list of
ions, or on the command line `quantum-canary check qpu.forte-1 0,3`
(see Credentials above). IonQ's native gates (GPi and GPi2, with ZZ on Forte or
MS on Aria) include no delay instruction, so the T1, T2, T2\* and
frequency-offset probes cannot run there (with T1 and T2 seconds long they
would also need nearly twelve hours of circuit time per check); only the
gate error ε is measured, with IonQ's debiasing off. By default the ions share
circuits, each running its own random sequences, so ε includes crosstalk;
`canary.run_ionq(backend, ions, parallel=False)` probes one ion at a time. The
Report, `save`/`load`, `compare`, `Monitor` and the CLI work as on IBM; health is
RED if the gate fit failed and YELLOW if its χ²/dof is over the gate probe's
limit (there is no T2\*/T2 rule).

For a cost limit use `canary.run_ionq(backend, ions, max_cost=...)`, which
refuses a run whose IonQ estimate is higher, and
`canary.Report(canary.ionq.to_canary_report(...))` for the same Report.
Quantum Canary never prices runs itself.

## Advanced

- `canary.runner.run_ibm(backend, qubits)`: the full report behind `check`.
- `canary.runner.run_simulation(...)` and `canary.simulation`: the device
  simulator Canary was validated on, with every noise model and its source.

## Reproducing the paper

Everything behind the paper's figures, tables and Appendix A is in `research/`.
Install the pinned stack (it records the versions each part used) and the package:

```bash
pip install -r research/requirements.txt
pip install -e .
cd research/fig_generation
```

| Data (in `research/data/`) | Produced by | Paper output | Script in `research/fig_generation/` |
|---|---|---|---|
| `ideal_parity.csv` | `research/ideal_parity.py` (workflow `ideal_parity.yml`) | Fig. 2, Appendix A5 | `fig2.py`, `derivations.py` |
| `nisq_benchmark.csv` (+ `shard_inputs/` metadata) | `research/nisq_benchmark.py` (workflow `nisq_benchmark.yml`) | Figs. 3, 4, S1; Tables IV, S1–S6; the simulated predictions in Fig. 5 and Tables H1, H3 | `fig3.py`, `fig4.py`, `fig5.py`, `table1.py`, `fig6.py`, `table_hw.py` |
| `hardware/ibm_kingston_20261026T014902Z/` | `research/ibm_hardware.py sandwich ibm_kingston` | Figs. 5, S2; Tables H1–H9; Appendix A2, A4 | `fig6.py`, `fig7.py`, `table_hw.py`, `derivations.py` |
| `hardware/ionq_qpu.forte-1_[A-D]_*` | `research/ionq_hardware.py submit A,B,C,D qpu.forte-1 MAX_COST`, then `collect qpu.forte-1` | Fig. 6 | `fig8.py` |
| none | | Fig. 1 (architecture) and Appendix A1, A3 | `fig1.py`, `derivations.py` |

Each script writes to `research/figures/` (`figN.pdf`; `table1.tex`, `tables_supp.tex`,
`tables_hw.tex`). Script and paper numbering differ for three figures: `fig6.py` is Fig. 5,
`fig8.py` is Fig. 6, and `fig5.py` and `fig7.py` are Figs. S1 and S2. `table_hw.py`,
`fig8.py` and `derivations.py` also print the numbers the text quotes that no table shows.
Hardware data other than the `ibm_kingston_20261026T014902Z` run and IonQ runs A–D, and
everything in `research/data/archive/`, come from earlier versions of the package and are
not used.

## Citing

If Quantum Canary helps your work, please cite it: the "Cite this repository"
button on GitHub (from
[CITATION.cff](https://github.com/singh-kishu257/quantum-canary/blob/main/CITATION.cff))
gives the reference.

## License

MIT. See [LICENSE](https://github.com/singh-kishu257/quantum-canary/blob/main/LICENSE).
