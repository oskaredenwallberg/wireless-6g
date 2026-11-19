# Power allocation research

Study power allocation and scheduling using power-dependent CSI. Start with
ground-truth rates and exact optimization baselines; introduce predicted CSI and
long-term QoS as separate research steps. Repository modification boundaries are
defined in the root [AGENTS.md](../../../AGENTS.md).

## Layout

```text
power_allocation/
├── __init__.py
├── README.md
├── modules/          # Reusable functions and classes
├── scripts/          # Experimental process runners
├── analysis/         # Analysis of experiment results and plots
├── notes/            # Concise research findings
├── references/       # Background papers, including s3_paper.pdf
├── conversions/      # Existing lookup tables
├── results/          # Generated numerical outputs and figures
├── test.ipynb        # Existing exploratory notebook; retained in place
└── paper_notes.md    # Existing notes; retained in place
```

## Responsibilities

- **modules/** contains reusable functions and classes with explicit inputs and
  outputs. Importing a module should not load datasets, run experiments, or save
  plots. Keep the existing rate calculation in `modules/metrics.py`. Add focused
  modules for scheduling, power allocation, or data handling when implementing
  those capabilities.
- **scripts/** contains experimental process runners. Scripts select the BS,
  random seed, UE subset, and experiment settings; call reusable modules; and
  report results. Keep reusable algorithms in `modules/`.
- **analysis/** is for analysis of experiment results and plots. Notebooks can
  support interactive exploration using the same reusable module implementations.
- **notes/** contains distilled findings: the conclusion, conditions under which
  it holds, and a pointer to the supporting experiment and results. Distinguish
  validated findings from hypotheses and historical observations. Existing claims
  in `paper_notes.md` have not been revalidated by this organizational change.
- **references/** contains background literature. `s3_paper.pdf` describes the
  previous PDCT work that supplies counterfactual CSI for downstream allocation;
  it is separate from this project's experimental findings.
- **conversions/** contains the existing lookup tables. Preserve their contents
  and the accepted CSI-to-rate model unless a change is explicitly requested.
- **results/** contains generated outputs grouped by experiment and run. Keep
  numerical results, figures, and reproduction settings together. Record seeds,
  BS and sampled UE identifiers, experiment parameters, objective values, runtime,
  assignments, and allocated powers as applicable. Raw datasets remain in their
  existing repository-level location and are read-only.

## Working incrementally

Keep each change focused on one research question. Introduce reusable functions
and their correctness checks as needed. Leave unused folders empty rather than
adding placeholder files.

The existing notebook and notes remain in place so that their relocation or
refactoring can be reviewed separately. The root `.gitignore` currently ignores
notebooks, CSV files, and `results/` directories; generated results remain local
by default.

## Prototype experiments

Run from the repository root using the existing environment:

```bash
.venv/bin/python -B -m wireless.power_allocation.scripts.run_baselines --experiment power
.venv/bin/python -B -m wireless.power_allocation.scripts.run_baselines --experiment scheduling
.venv/bin/python -B -m wireless.power_allocation.scripts.run_baselines --experiment joint
.venv/bin/python -B -m wireless.power_allocation.scripts.run_baselines --experiment statistics
```

The default dataset is BS1 and the default seed is 2, reproducing the notebook's
UE selection. Use `--data`, `--seed`, or `--solver` to override these settings.
Results are printed without generating output files. `-B` avoids writing Python
bytecode into imported read-only directories.

`modules/baselines.py` provides `optimize_power`, `optimize_scheduling`, and
`optimize_joint`. Each returns an `Allocation` containing the assignment, powers,
rates, runtime, status, and available solver statistics. UE indices are local to
the supplied table. Runtime covers each optimization function call, excluding
dataset loading and CSI-to-rate conversion. Inputs use powers 1..PL W; the script
uses the original ten levels and the 400 W budget.
CVXPY's optimal status is subject to the solver's tolerances; inspect the reported
MIP gap before treating a result as an exact oracle. Solver statistics retain the
solver's native conventions, including the sign of its dual bound.

Power and joint optimization retain the notebook's binary CVXPY formulations.
Scheduling uses exact linear assignment, correcting the notebook's missing RB
constraint and erroneous rate-based power constraint. The joint comparison uses
optimal scheduling at 4 W (S), replacing the infeasible averaged baseline.
`modules/metrics.py` also provides the notebook's rate-curve statistics without
changing the CSI-to-rate calculation. The original notebook is retained as a
historical prototype; its scheduling formulation and joint ratio remain invalid.
