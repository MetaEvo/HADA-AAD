"""
MetaBox MO (Multi-Objective) Domain Utilities
Utility functions for the multi-objective black-box optimization domain
"""
import sys
sys.path.insert(0, '/hada')
from config import MODEL_NAME as MODEL

QUESTION_ID = "problem_id"

import numpy as np
from typing import List, Tuple


def format_input_dict(row, prev_gen_info=None):
    """Convert a csv row into the input dict for TaskAgent.forward."""
    prob = {}
    prob['domain'] = 'metabox_mo'
    prob['problem_id'] = str(row.get('problem_id', ''))
    prob['suite'] = str(row.get('suite', 'wfg'))
    prob['instance'] = int(row.get('instance', 0))
    prob['dimension'] = int(row.get('dimension', 28))
    prob['n_objectives'] = int(row.get('n_objectives', 5))
    prob['task_instruction'] = get_instruction()
    
    return prob


def get_instruction() -> str:
    """Return the task instruction for the MetaBox MO WFG domain"""
    instruction = """You are an expert in multi-objective optimization (MOO).

## Codebase Structure (/hada/metabbo/):

### 1. Evolutionary Algorithm Layer
- **ec_algorithm.py**: The main evolutionary algorithm implementation. Contains the optimizer class that handles population initialization, iteration loop, solution evaluation, and result tracking. For multi-objective optimization, this is where you implement Pareto dominance, non-dominated sorting, and diversity maintenance.
- **param_controller.py**: Parameter controller interface. Defines the abstract interface for dynamic parameter adjustment.

### 2. Meta-Learning Layer
- **meta_learning.py**: Meta-learning controller that dynamically adjusts algorithm parameters during optimization. Uses a neural network to map observations to parameter values.

## Problem API (pymoo WFG problems, 28-dim, 5 objectives):

The problems use pymoo's built-in WFG classes (WFG1-WFG9).

```python
# IMPORTANT: Input bounds are NOT [0, 1]!
# xl = [0, 0, ..., 0] (all zeros)
# xu = [2, 4, 6, 8, ..., 2*(i+1)] for each dimension i (pymoo's actual bounds)
# Population MUST be initialized within [xl, xu]

obj_vector = problem.func(x)  # x: 2D array [NP, dim], returns [NP, 5]
problem.dim        # 28
problem.n_obj      # 5 objectives
problem.lb         # shape (dim,) - all zeros (from wfg.xl)
problem.ub         # shape (dim,) - [2, 4, 6, ..., 56] (from wfg.xu)
problem.wfg        # The underlying pymoo WFG object
problem.wfg.__class__.__name__  # e.g., 'WFG1', 'WFG2', etc.
```

## CRITICAL Rules:
1. **Input Format**: `x` MUST be 2D numpy array `[NP, dim]`
   - Single solution: `problem.func(x.reshape(1, -1))[0]`
   - Population: `problem.func(population)` returns `[NP, 5]`
2. **Bounds**: `lb = problem.lb` (all zeros), `ub = problem.ub` ([2, 4, 6, ..., 56])
   - Initialize population: `pop = rng.rand(NP, dim) * (ub - lb) + lb`
3. **Evaluation**: Use `problem.func(x)`, NOT `problem(x)` or `problem.eval(x)`
   - `evaluate_problem(problem, x)` in `ec_algorithm.py` already reshapes 1D input to 2D and returns a scalar float

## 5 Objectives (WFG problems)

## Algorithm Guidelines:
- Convert to scalar if needed: `scalar = obj @ weights`
- Track Pareto front throughout optimization
- **CRITICAL**: You MUST track and return ALL evaluated solutions (archive), not just the final population
- The archive should include: initial population + all trial/offspring solutions evaluated during optimization
- Return **archive_positions**: a **list of 1D arrays** (all solution positions ever evaluated)

## CRITICAL Output Requirements:
- Algorithm must return `archive_positions`: a **list of 1D arrays** containing ALL evaluated solutions (initial population + all offspring/trial vectors)
- DO NOT change `evaluate_problem(problem, x)` signature - it MUST return a **scalar float**
- External scoring will: `problem.func(x.reshape(1, -1))[0]` for each solution in `archive_positions`
- See `domains/metabox_mo/dqn_de_util.py` for how evaluation works: it extracts `archive_positions` from stats and evaluates each solution to compute the Pareto front for HV calculation

## Scoring:
- Score = Normalized Hypervolume (using pymoo WFG reference points)
- WFG objectives are normalized: f_norm = (f_raw - z*) / (z^nadir - z*)
  where z* = [0, 0, 0, 0, 0] and z^nadir = [2, 4, 6, 8, 10] (pymoo WFG scaled values for M=5)
- HV is computed in normalized space with reference point [1.1, 1.1, 1.1, 1.1, 1.1] (5 dimensions)
- Final Score = HV_raw / (1.1^5), range [0, 1]
- Higher Score = better Pareto front coverage and convergence

EVALUATION COUNTING:
- Evaluations are tracked via the `evals` variable in `ec_algorithm.py`
- Each time you call `evaluate_problem(problem, x)` or `problem.func(x)`, you MUST increment `evals += 1`
- The optimization loop runs while `evals < self.max_evals`
- If you change the algorithm, ensure `evals` is incremented correctly for every function evaluation

⚠️ IMPORTANT: Before implementing changes, READ the domain code at `/hada/domains/metabox_mo/dqn_de_util.py` to understand the exact scoring logic, Pareto front evaluation, and return format requirements.
"""
    return instruction


def dominates(obj1: np.ndarray, obj2: np.ndarray) -> bool:
    """Check whether obj1 dominates obj2"""
    return np.all(obj1 <= obj2) and np.any(obj1 < obj2)


def non_dominated_sort(objectives: np.ndarray) -> Tuple[List[List[int]], List[int]]:
    """
    Non-dominated sort (NSGA-II style)

    Returns:
        fronts: list of index lists, one per front
        ranks: rank of each solution
    """
    n = len(objectives)
    fronts = []
    ranks = [-1] * n
    
    dominated_count = [0] * n
    dominates_set = [[] for _ in range(n)]
    
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(objectives[i], objectives[j]):
                dominates_set[i].append(j)
                dominated_count[j] += 1
            elif dominates(objectives[j], objectives[i]):
                dominates_set[j].append(i)
                dominated_count[i] += 1
    
    # Front 0: non-dominated solutions
    front_0 = [i for i in range(n) if dominated_count[i] == 0]
    fronts.append(front_0)
    for i in front_0:
        ranks[i] = 0
    
    # Subsequent fronts
    k = 0
    while len(fronts[k]) > 0:
        next_front = []
        for i in fronts[k]:
            for j in dominates_set[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
                    ranks[j] = k + 1
        k += 1
        if len(next_front) > 0:
            fronts.append(next_front)
        else:
            break
    
    return fronts, ranks