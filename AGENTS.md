# Agent instructions: power allocation research

## Mandatory modification boundary

These rules apply throughout this repository. Treat them as hard limits on every
task, including fixes, refactors, formatting, tests, generated files, and tooling.

- **The only editable project area is `src/wireless/power_allocation/`.** Create,
  modify, move, or delete files there only as needed for the user's requested task.
- **`src/wireless/csi_prediction/` is strictly read-only.** It contains the previous
  CSI prediction project. You may read its code and import its existing interfaces,
  but must not edit, format, rename, move, delete, regenerate, or overwrite anything
  in that directory. Do not retrain models or regenerate its artifacts as a side
  effect of power allocation work.
- **All other repository paths are read-only by default.** This includes shared
  code, data, notebooks outside the allowed directory, dependencies, configuration,
  and repository metadata. Do not modify them to make an in-scope change work.
- The root `AGENTS.md` may be updated only when the user explicitly requests an
  update to these instructions. Its creation does not authorize other changes.
- A task involving power allocation does not implicitly authorize edits to its
  dependencies or to the CSI prediction project. If a necessary change falls
  outside the allowed area, explain the exact path and reason, and obtain explicit
  authorization before changing it. Otherwise, use the existing read-only interface
  or implement the adaptation within `src/wireless/power_allocation/`.
- Keep tool outputs, caches, solver logs, and generated artifacts from writing into
  protected paths. Scope commands accordingly; do not run repository-wide tools
  that rewrite files. Do not bypass this boundary through scripts, symlinks, or
  changes to these instructions.
- Before finishing, inspect the working-tree changes and confirm that every change
  made for the task is within its authorized paths. Preserve unrelated user changes.

These are agent instructions, not a filesystem sandbox. Their lack of technical
enforcement does not make them optional. Only an explicit user instruction granting
a specific exception can expand the modification boundary.

## Research goal and approach

Study downlink power allocation and scheduling in MIMO-OFDM systems. The long-term
goal is to use power-dependent CSI, eventually including predictions from the
previous project, to improve total system throughput / spectral efficiency while
providing every user enough service to meet a minimum QoS requirement over time.
Fairness does not mean equal instantaneous power or equal instantaneous rates.

Proceed incrementally: solve small problems exactly or near-exactly, establish
strong baselines, and add complexity one axis at a time. Prefer simple,
interpretable optimization and exploit mathematical structure before introducing
learning. Distinguish global optimality guarantees, conditional optimality, and
heuristic results. Learning is justified by demonstrated computational or structural
limitations, rather than being the default solution.

## CSI, rates, and accepted assumptions

- Data are conceptually `CSI[power_level, UE, RB, CSI_feature]`, with powers
  `{1, ..., 10}` W and approximately 11,000 UE samples and 100 RBs per BS. There are
  five BS datasets. Current experiments use BS1; analyze each BS separately unless
  aggregation is explicitly intended.
- The previous Power-Domain CSI Transformer (PDCT) predicts CSI at alternative
  powers from CSI measured at a reference of 4 W per RB. It is a possible future
  component, not a constraint on the new optimization design.
- Use ground-truth CSI and rate tables for initial experiments. The decision model
  is `power -> CSI(power) -> estimated rate`, rather than an assumed analytical
  rate function of power.
- The existing rate calculation uses RI, CQI1, and CQI2. PMI is not directly used;
  appropriate precoding is assumed. Preserve this accepted PHY simplification and
  the CSI-to-rate lookup tables unless the user explicitly requests a change.
- Respect the existing metric and units. Current rate calculations divide by
  `1e6`; do not silently relabel a rate as spectral efficiency without accounting
  for bandwidth normalization.
- Population-average rates appear increasing with diminishing returns. Individual
  UE/RB rate curves can be non-monotonic and non-concave. Their measured tables are
  the source of truth for exact instantaneous optimization. Do not smooth them,
  discard power choices, or assume monotonicity or concavity unless the experiment
  explicitly introduces and evaluates that approximation.

## Current experimental scope

The initial problem uses one BS, 100 sampled UEs, 100 RBs, discrete per-RB powers
from 1 to 10 W, a total power budget of **at most 400 W**, and one instantaneous
state. Every RB serves exactly one UE and every sampled UE receives exactly one
RB. There is no off/zero-power choice and no instantaneous minimum-QoS constraint.
Do not require the optimizer to spend the entire budget.

Use four feasible, comparable reference cases on each common sampled realization:

| Case | UE-RB scheduling | RB power |
| --- | --- | --- |
| U | Fixed/random pairing | Uniform 4 W |
| P | Same fixed pairing as U | Optimized under the budget |
| S | Optimal one-to-one assignment | Uniform 4 W |
| PS | Jointly optimized one-to-one assignment | Jointly optimized under the budget |

- Fixed-pairing power allocation is a discrete multiple-choice knapsack-type
  problem. Exact mixed-integer optimization or dynamic programming may apply.
- Fixed-power scheduling is a linear assignment problem; prefer
  `scipy.optimize.linear_sum_assignment` where appropriate. With per-RB powers
  fixed, assignment must use each RB's actual power when constructing its weights.
- Joint optimization is the global benchmark when solved to certified optimality.
  Record solver status and any bound/gap; a feasible incumbent is not automatically
  a proven optimum.
- The expression `samples[4 - 1, :, :].sum() / RB` is **not a feasible scheduling
  baseline**: it averages over all UE-RB pairs. Use an actual assignment for U and
  optimal assignment at 4 W for S. Do not interpret earlier joint gain ratios that
  used the invalid baseline.

## Evaluation and near-term direction

The following priorities guide requested work; they do not authorize implementing
the entire roadmap without a user request.

1. Establish exact scheduling at 4 W and correct the joint comparison baseline.
2. Standardize U, P, S, and PS evaluation over many reproducible random 100-UE
   subsets. Use the same realization across methods and fixed, recorded seeds.
3. Evaluate alternating optimization: optimize power for a fixed assignment, then
   optimize assignment for the fixed RB powers. Track the objective after each
   update, use deterministic tie handling, and stop on no improvement with explicit
   numerical tolerances and a finite iteration cap. Check for cycling under ties.
   It is a conditional optimization method, not a guarantee of the joint optimum.
4. Compare alternating results with the joint oracle: total rate, ratio/gap,
   runtime, iteration count, convergence curve, and initialization sensitivity.
5. Continue rate-curve diagnostics: first and second differences, frequencies and
   magnitudes of monotonicity/diminishing-return violations, and BS differences.

Store assignments and per-RB powers as well as total rates. Record total allocated
power for every solution and validate assignment feasibility, allowed power levels,
and the budget. Report objective quality and runtime with a consistent timing
definition; compare approximations against the strongest available oracle.

## Deferred extensions and methodological background

- **Temporal QoS:** eventually use service history such as EWMA rates or service
  deficits/virtual queues to provision minimum service over time. Consider both
  service deficits and the marginal benefit of power; avoid imposing instantaneous
  max-min fairness as a substitute for the intended QoS requirement.
- **Predicted CSI:** later optimize with true CSI and predicted CSI separately,
  then evaluate both decisions using true CSI. Measure the decision-level loss,
  including scheduling and eventually QoS effects, rather than prediction error
  alone.
- **Temporal simulation:** sampled UE positions are not physical trajectories.
  Clearly label independent pseudo-time sampling and any ergodicity assumption;
  realistic mobility and correlated channel dynamics require suitable simulation.
- **Scale:** larger UE populations require selecting who is served at each time;
  multiple BSs may introduce association, coordination, and interference. Neither
  extension is part of the current baseline.
- **Learning:** after exact and structured optimization, investigate approximate
  methods, supervised optimizer imitation, graph models for scale, and eventually
  RL for temporal decisions only when justified and explicitly requested.

Prior work is inspiration, not a prescribed formulation: Nayebi et al. for
fairness-oriented optimization; Chakraborty et al. for structured optimization;
Koc et al. for optimizer imitation; Rahmani et al. for rate/fairness tradeoffs and
RL; Zhao et al. for graph learning; Björnson and Sanguinetti for scalable network
architecture. Their channel/rate models differ from this project's CSI-derived
discrete tables, so applicability and guarantees must be established here.

Do not introduce QoS constraints, predicted-CSI experiments, learning, multi-BS
coupling, or changes to the rate model into the current baselines unless explicitly
requested. Design in-scope code so these extensions remain possible without
prematurely implementing them.
