import sys
sys.path.insert(0, '/hada')
from config import MODEL_NAME as MODEL

QUESTION_ID = "problem_id"

def format_input_dict(row, prev_gen_info=None):
    """Convert a csv row into the input dict for TaskAgent.forward.

    Expected columns in `row`: `problem_id`,`dimension`,`instance`.
    Returns a dict with keys: `problem_id`, `dimension`, `instance`, and
    `task_instruction` to tell the task agent what to do.
    """
    prob = {}
    prob['domain'] = 'bbob_constrained'
    prob['problem_id'] = str(row.get('problem_id', ''))
    prob['dimension'] = int(row.get('dimension', 10))
    prob['instance'] = int(row.get('instance', 1))
    prob['constraint_num'] = int(row.get('constraint_num', 1))
    # Pass the inline metadata through to avoid re-reading the dataset file during evaluation
    if 'function' in row and row.get('function') != '':
        prob['function'] = int(row['function'])
    if 'opt_val' in row and row.get('opt_val') != '':
        prob['opt_val'] = float(row['opt_val'])
    
    # Add a dedicated task instruction telling the task agent to use the tools to modify the code for constrained optimization
    prob['task_instruction'] = f"""You are an expert optimization algorithm researcher. Your task is to modify the evolutionary algorithm to solve BBOB CONSTRAINED optimization problems.

IMPORTANT: You MUST use the `editor` tool to actually modify the code files. Do NOT just describe changes - you must USE the editor tool with command='str_replace' to make the changes.

MANDATORY FIRST STEP - STUDY THE BASELINES BEFORE WRITING ANY CODE:
Before you edit `ec_algorithm.py`, you MUST read at least TWO of the strong reference
implementations under `/hada/baselines/cons_code/` using the `editor` tool
(`command='view'`). These are complete, working constrained optimizers that were
benchmarked on this exact suite - they encode proven mechanisms you cannot guess:
  - `/hada/baselines/cons_code/l_shade_boc.py`              (L-SHADE-BOC: SHADE engine + adaptive penalty)
  - `/hada/baselines/cons_code/bp_eps_ma_es.py`             (BP-epsMAg-ES: epsilon ranking + Jacobian repair)
  - `/hada/baselines/cons_code/al1_cma_es.py`               (AL1-CMA-ES: augmented Lagrangian)
  - `/hada/baselines/cons_code/_constrained_es.py`, `basic_optimizer.py`, `problem_utils.py`  (shared bases + violation convention)
  - `/hada/baselines/cons_code/paper.md`                    (one-line description of each baseline)
You are expected to UNDERSTAND how these baselines handle constraint violation, ranking
and feasibility before designing your own mechanism. Adapting a proven baseline and
improving on it usually beats inventing an untested scheme. Skipping this step and
rewriting from scratch is the single most common reason a generation regresses.

## Codebase Structure (/hada/metabbo/):

### 1. Evolutionary Algorithm Layer
- **ec_algorithm.py**: The main evolutionary algorithm implementation. Contains the optimizer class that handles population initialization, iteration loop, solution evaluation, and result tracking. This is where you implement the core search algorithm and constraint handling.
- **param_controller.py**: Parameter controller interface. Defines the abstract interface for dynamic parameter adjustment.

### 2. Meta-Learning Layer
- **meta_learning.py**: Meta-learning controller that dynamically adjusts algorithm parameters during optimization. Uses a neural network to map observations to parameter values.

### 3. Reference Implementations - STRONG BASELINES (READ THESE!)
Full, working constrained-optimizer implementations are available under `/hada/baselines/cons_code/`.
These are real algorithms benchmarked on this very suite. READ them with the `editor` tool
before designing your own algorithm - they are the single best source of concrete, runnable
mechanisms. Do NOT copy them verbatim into `ec_algorithm.py` (different interfaces), but
study and adapt their ideas:

- **l_shade_boc.py** (`L-SHADE-BOC`): success-history DE (Cauchy F / Normal CR memories,
  `current-to-pbest/1`, archive 2.6x pop, linear population size reduction) PLUS an adaptive
  penalty factor `PF` that is decreased when the feasible ratio exceeds `p_feas` and otherwise
  recomputed from trade-off candidate penalties. This is the reference for (B)+(C).
- **bp_eps_ma_es.py** (`BP-epsMAg-ES`): (mu/mu_w, lambda)-ES with epsilon-constrained ranking
  and a polynomial epsilon annealing schedule, Jacobian-based constraint repair
  (`delta = -pinv(J) * violation`), and restarts on stagnation. Reference for (A)+(D).
- **al1_cma_es.py** (`AL1-CMA-ES`, *needs the `cma` package*): CMA-ES driven by an augmented
  Lagrangian; penalty coefficients from the IQR heuristic, increasing-population restarts.
- **sacobra.py** (`SACOBRA`): surrogate-assisted constrained optimizer; RBF/IDW surrogate over
  (x -> objective, x -> violation), infill by expected improvement, Latin-Hypercube init.
  Only worthwhile when evaluations are very expensive.
- **mde_cgo.py** (`MDE_CGO`): multi-population/coevolution DE with explicit penalty bookkeeping.
- **_constrained_es.py** / **basic_optimizer.py** / **problem_utils.py**: shared bases and the
  `(costs, penalties) -> problem.eval` convention - read these to understand how the reference
  algorithms count objective vs constraint and how they sum violations.
- **paper.md**: short descriptions and citation notes for each baseline.

NOTE: these reference files are read-only background material. Your output is still a single
self-contained implementation inside `/hada/metabbo/ec_algorithm.py`.

## Key Points for Constrained Optimization:

1. **Constraint Satisfaction**: The scorer defines feasibility as a *total violation*, not a per-constraint check:
   - `violation(x) = sum(max(0, g_i(x)))`, and `x` is feasible iff `violation(x) <= 1e-10`
   - `problem.constraint(x)` returns an array of constraint values; the scorer sums only the positive parts
   - A tiny positive slack (up to 1e-10 in total) still counts as feasible - use this same measure so your feasibility screening agrees with the scorer
2. **Common Approaches**:
   - Penalty method: Add large penalty to objective when constraints are violated
   - Repair method: Project infeasible solutions back to feasible region
   - Constraint-aware EA: Modify search operators to respect constraints

2b. **PROVEN TECHNIQUES FROM STRONG BASELINES (a menu to explore, not a recipe)**

The following mechanisms are drawn from established constrained optimizers that perform well on this benchmark. They are a *toolbox*, not a required combination: pick, adapt, and COMBINE them creatively. A novel recombination or an improvement of one of these often beats copying any single one. Try several and keep what actually raises your score.

   - **(A) Epsilon-constrained ranking (from epsilon-MA-ES style methods).** Instead of pure feasibility, rank candidates by the *epsilon-feasible order*: treat any individual with total violation `<= epsilon` as feasible and compare those by objective; compare the rest by violation. Anneal `epsilon` from a large initial value (e.g. `median` of the initial population's violations) down toward 0 over generations (a polynomial or exponential schedule), so early search explores objective-good regions and late search strictly enforces feasibility. This avoids trapping the whole population on the constraint boundary too early.
   - **(B) Adaptive penalty factor with feasibility feedback (from L-SHADE-BOC style methods).** Maintain a single scalar penalty factor `PF` and rank by `fitness = objective + PF * total_violation`. Update `PF` based on the fraction of feasible individuals `r_feas` in the current population: if many individuals are feasible, DECREASE `PF` (encourage objective descent into the feasible region); if too few are feasible, INCREASE `PF` or compute candidate penalty factors from trade-off pairs of infeasible solutions and pick one that balances objective vs violation. This is a much more stable estimator than a fixed huge penalty.
   - **(C) Success-history parameter adaptation with external archive (from L-SHADE / SHADE lineage).** Keep memories of successful `F` and `CR`: sample `F` from a Cauchy and `CR` from a Normal around the running means, record only successful pairs, and reweight by the objective improvement. Use `current-to-pbest/1` mutation with an external archive of recently replaced parents (archive ~ `2.6 x` population size) to add diversity. Combine with **linear population size reduction** (start large, shrink to a small population near the budget's end) so the final budget is spent on intense local refinement.
   - **(D) Jacobian-based constraint repair (from epsilon-MA-ES repair).** When an offspring violates the constraints, occasionally (e.g. every `dim` generations, with a probability) estimate the gradient of the total violation by finite differences and take a Newton/Gauss-Newton step `delta = -pinv(J) * violation` to move it back toward feasibility. This can rescue good-objective-but-infeasible candidates instead of discarding them. Only spend repair effort on candidates whose objective is promising.
   - **(E) Learned / adaptive parameter control (from DRL-driven DE like LAMDE / MeCO).** Instead of hand-tuning `F`/`CR`, let a light-weight controller (a small policy, a bandit over discrete F/CR pairs, or a simple online-regression rule) choose the mutation/parameter based on observations such as search progress, recent improvement rate, and the current population's feasibility ratio. This adapts automatically across the very different constraint landscapes of this suite. Keep the controller cheap so it does not eat the evaluation budget.
   - **(F) Feasibility-first elitism with an explicit feasible incumbent.** Always keep a dedicated "best FEASIBLE" incumbent separate from the general best, update it whenever any feasible point is found, and guarantee the run ends by returning it. This is the single most important safeguard: it converts occasional feasibility discoveries into a guaranteed non-zero score.

   **How to use this menu:** These are composable. For example, (B) or (A) gives a principled ranking; (C) supplies the strong search engine; (D) adds repair; (E) makes the parameters self-tuning. Strong submissions typically combine a *feasibility-aware ranking*, a *success-adaptive DE engine*, and a *guaranteed feasible incumbent*. But do not just stack everything blindly: each mechanism costs parameters and can interact badly. Experiment, measure on the validate split, and keep only combinations that genuinely help. Introducing a NEW mechanism or a NEW combination not listed here is encouraged.
3. **Constraint handling is the highest priority**
   A pure objective-value-greedy search (e.g. plain DE with `if trial_f < fitness[i]`)
   tends to FAIL in this domain: it races toward regions where the objective is
   excellent but the constraints are violated, and the feasibility gate then scores
   that problem 0. Solid constrained optimizers therefore balance objective progress
   against constraint satisfaction during the search instead of ranking candidates by
   objective alone.

   Explore and combine the established family of constraint-handling techniques until
   the search reliably produces feasible solutions without giving up objective quality.
   It is up to you which techniques to use - the key is to actively experiment with
   different constraint-handling strategies rather than relying on a single fixed scheme.
   - ALWAYS terminate the run on a truly feasible `gbest` (violation <= 1e-10) whenever
     any feasible point was ever found, regardless of its objective value. Track the
     best FEASIBLE solution separately from any other incumbent you maintain.
4. **Evaluation**: Only `problem(x)` counts as evaluation. `problem.constraint(x)` does NOT consume evaluation budget.
5. **Constraint count**: The input dict carries `constraint_num` - the number of constraints active on the problem. Keep constraint handling generic over the constraint array length instead of hard-coding it.

## HOW THE SCORE IS COMPUTED (read this carefully):

The final `gbest` you return is scored as follows:

- RI = `(initial_best - gbest_f) / (initial_best - opt_val)`, clipped to [0, 1]
- **A FEASIBILITY GATE COMES FIRST**: if the returned `gbest` violates the constraints (per the total-violation measure above), that problem scores **0**, regardless of its objective value. Optimizing an infeasible point is worth nothing - always end the run with a feasible `gbest` whenever feasible points were found.
- `initial_best` (the denominator's reference) is chosen by the scorer, not by you:
  - it is `initial_population_best` when the fittest individual of the *initial population* is feasible;
  - otherwise it falls back to `initial_gbest_f` (the official f(x0) evaluation).
- `initial_gbest_f` must remain the objective value of the official initial solution `x0` that the optimizer evaluated at start-up. Do NOT degrade it on purpose: a deliberately worse `initial_best` inflates the score without improving the search, and the scorer still uses `initial_population_*` to decide the reference point.
- The budget is `max_evals = 1000 * dim` for every instance in this domain (e.g. 20000 evaluations at dim=20). Design your search so it saturates the budget without exceeding it.

## NO SCORE GAMING (hard rule)

The score is meant to measure how well your algorithm handles constraints. Manipulating the
reported reference values is NOT progress and will not be accepted. In particular, do NOT:

- pass artificially unfavourable `initial_population_positions` / `initial_population_fitness`
  (e.g. sampled far from the optimum, or from a deliberately poor region) to enlarge the
  denominator `initial_best - opt_val`;
- degrade `initial_gbest_f`, `initial_population_best` or any other reported reference value
  on purpose, or return a stale/wrong value for them;
- make the initial population feasible, repaired or feasibility-biased in order to shift the
  scorer's reference point;
- report a `gbest_f` that does not correspond to the returned `gbest`, or use a `gbest_f`
  measured on a different point than the one you return;
- tune anything whose only effect is to change the reported numbers while the search itself
  stays the same.

The initial population must be a plain, uniform random first sample, evaluated once, reported
unchanged. All of your effort belongs in the search mechanism: reach the feasible region
earlier, descend the objective once feasible, and preserve feasibility while improving.
A higher score must come from a genuinely better constrained optimizer, not from a moved
baseline. Treat any edit whose purpose is to change the reference value instead of the search
as a failure of the task.

## CRITICAL Output Requirements:
- Algorithm must return `gbest` (best FEASIBLE solution found) and, in `stats`, the keys `gbest_f`, `initial_gbest_f`, `initial_population_best`, `initial_population_positions` and `initial_population_fitness`
- The scorer reads `stats['gbest']`, `stats['gbest_f']`, `stats['initial_gbest_f']` and the three `initial_population_*` keys; if you remove or rename them the run fails
- `initial_population_best` is the **objective value of the fittest individual in the initial population** (taken at `argmin(initial_population_fitness)`), whether or not that individual is feasible. Do not interpret it as "best feasible of the initial population".
- `initial_population_positions` and `initial_population_fitness` must hold the initial population as it was generated, before any generation step; the scorer re-checks the feasibility of that fittest individual through `problem.constraint(x)`.
- DO NOT change `evaluate_problem(problem, x)` signature - it MUST return a **scalar float**
- External scoring checks the feasibility of `gbest` and of the initial population through `problem.constraint(x)`, then scores the returned `gbest_f` against the known optimum.

## EVALUATION COUNTING:
- Evaluations are tracked via the `evals` variable in `ec_algorithm.py`
- Each time you call `evaluate_problem(problem, cand)`, you MUST increment `evals += 1`
- The optimization loop runs while `evals < self.max_evals`
- IMPORTANT: Only `problem(x)` counts as evaluation. `problem.constraint(x)` does NOT consume evaluation budget. You can call `problem.constraint(x)` freely to check feasibility without worrying about evaluation cost.

MANDATORY REQUIREMENT: You MUST make at least ONE meaningful improvement. Simply viewing the code without making changes is NOT acceptable.

NOTE: The scoring is handled externally. Do NOT modify any scoring or evaluation code. Only modify the algorithm implementation.

⚠️ IMPORTANT: Before implementing changes, READ the domain code at `/hada/domains/bbob_constrained/dqn_de_util.py` to understand the exact scoring logic, constraint handling, evaluation counting, and return format requirements.

"""
    return prob