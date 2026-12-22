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
    prob['domain'] = 'bbob_unconstrained'
    prob['problem_id'] = str(row.get('problem_id', ''))
    prob['dimension'] = int(row.get('dimension', 10))
    prob['instance'] = int(row.get('instance', 1))
    # Pass the inline metadata through to avoid re-reading the dataset file during evaluation
    if 'function' in row and row.get('function') != '':
        prob['function'] = int(row['function'])
    if 'opt_val' in row and row.get('opt_val') != '':
        prob['opt_val'] = float(row['opt_val'])
    
    # Add a dedicated task instruction telling the task agent to use the tools to modify the code
    prob['task_instruction'] = f"""You are an expert optimization algorithm researcher. Your task is to improve the evolutionary algorithm to solve BBOB (Black-Box Optimization Benchmark) problems.

IMPORTANT: You MUST use the `editor` tool to actually modify the code files. Do NOT just describe changes - you must USE the editor tool with command='str_replace' to make the changes.

## Codebase Structure (/hada/metabbo/):

### 1. Evolutionary Algorithm Layer
- **ec_algorithm.py**: The main evolutionary algorithm implementation. Contains the optimizer class that handles population initialization, iteration loop, solution evaluation, and result tracking. This is where you implement the core search algorithm (PSO, DE, CMA-ES, etc.).
- **param_controller.py**: Parameter controller interface. Defines the abstract interface for dynamic parameter adjustment. You can implement custom controllers here.

### 2. Meta-Learning Layer
- **meta_learning.py**: Meta-learning controller that dynamically adjusts algorithm parameters during optimization. Uses a neural network to map observations to parameter values.

## CRITICAL Output Requirements:
- Algorithm must record, in `stats`, the keys `gbest_f` and `initial_gbest_f`
- `gbest_f` is the best objective value after the run; `initial_gbest_f` is the best value of the initial population
- The scorer reads `stats['gbest_f']` and `stats['initial_gbest_f']`; if you remove or rename them the run fails
- DO NOT change `evaluate_problem(problem, x)` signature - it MUST return a **scalar float**

## EVALUATION COUNTING:
- Evaluations are tracked via the `evals` variable in `ec_algorithm.py`
- Each time you call `evaluate_problem(problem, cand)`, you MUST increment `evals += 1`
- The optimization loop runs while `evals < self.max_evals`
- If you change the algorithm, ensure `evals` is incremented correctly for every function evaluation

NOTE: The scoring is handled externally. Do NOT modify any scoring or evaluation code. Only modify the algorithm implementation.

⚠️ IMPORTANT: Before implementing changes, READ the domain code at `/hada/domains/bbob_unconstrained/dqn_de_util.py` to understand the exact scoring logic, evaluation counting, and return format requirements.
"""
    return prob