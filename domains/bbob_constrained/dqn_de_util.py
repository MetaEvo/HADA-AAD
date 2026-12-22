import os
import importlib.util
import csv
import math
import numpy as np

# Import global configuration
import sys
sys.path.insert(0, '/hada')
from config import set_global_seed, SEED, MODEL_NAME

# Set global seed at module load time
set_global_seed()


def load_opt_vals():
    """Load dataset.csv and return a dict {(function, instance, dimension): opt_val}."""
    dataset_path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
    opt_vals = {}
    if os.path.exists(dataset_path):
        with open(dataset_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (int(row['function']), int(row['instance']), int(row['dimension']))
                opt_vals[key] = float(row['opt_val'])
    return opt_vals


def constraint_violation(problem, x):
    """Total constraint violation sum(max(0, g_i(x))).

    Uses the same measure as the optimizer's feasibility screening so the
    scorer and the algorithm agree on which points count as feasible.
    Returns 0.0 when the problem exposes no constraint API or raises.
    """
    try:
        g = problem.constraint(x)
    except Exception:
        return 0.0
    if g is None:
        return 0.0
    g = np.asarray(g, dtype=float).flatten()
    if g.size == 0:
        return 0.0
    return float(np.sum(np.maximum(0.0, g)))


def compute_ri_score(initial_gbest_f, gbest_f, opt_val, is_feasible=True):
    """Compute score = (initial_best - best) / (initial_best - opt).

    For constrained problems:
    - if the final solution is infeasible (is_feasible=False), the score is 0
    - if the final solution is feasible, score = (initial_best - best) / (initial_best - opt)
    - if opt_val is None, use (initial_best - best) / max(abs(initial_best), 1e-12) instead
    """
    if not is_feasible:
        return 0.0
    
    if opt_val is None:
        denom = max(abs(initial_gbest_f), 1e-12)
        score = (initial_gbest_f - gbest_f) / denom
        return max(0.0, min(1.0, score))
    
    if abs(initial_gbest_f - opt_val) < 1e-12:
        return 1.0 if gbest_f <= opt_val + 1e-12 else 0.0
    
    score = (initial_gbest_f - gbest_f) / (initial_gbest_f - opt_val)
    return max(0.0, min(1.0, score))


def run_de_and_score(inputs, log_fn=print, mode='test', controller=None, seed=None):
    """Run DQN-controlled DE and compute the RI score.
    
    Args:
        inputs: dict from domains.bbob_constrained.utils.format_input_dict
        Expected keys: 'problem_id','dimension','instance','constraint_num'
        log_fn: logging function
        mode: 'train' for training DQN (updates model), 'test' for evaluation only
        controller: optional external controller (shared across problems)
    
    Returns:
        prediction (string) in format "score|gbest_f|initial_gbest_f|opt_val"
    """
    # lazy import cocoex and DE module from metabbo
    import cocoex

    this_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'metabbo')
    # Add the metabbo directory to sys.path so relative imports inside the modules work
    if this_dir not in __import__('sys').path:
        __import__('sys').path.insert(0, this_dir)
    # load local ec_algorithm module
    spec = importlib.util.spec_from_file_location('ec_mod', os.path.join(this_dir, 'ec_algorithm.py'))
    ec_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ec_mod)
    
    # Create or use provided controller
    if controller is None:
        # load meta learning implementations
        spec2 = importlib.util.spec_from_file_location('meta_mod', os.path.join(this_dir, 'meta_learning.py'))
        meta_mod = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(meta_mod)
        model_path = os.path.join(this_dir, 'dqn_model.pt')
        controller = meta_mod.DiscreteDQNController(model_path=model_path, training=(mode == 'train'), seed=seed)

    # prepare suite filter (dimension + instance)
    dim = int(inputs.get('dimension', 10))
    inst = int(inputs.get('instance', 1))
    fes_per_dim = int(os.environ.get('BBOB_CONS_FES_PER_DIM', '1000'))
    max_evals = max(1000, fes_per_dim * dim)

    # Extract the function index from the problem_id string (e.g. f1_i1 -> 1)
    problem_id_str = inputs.get('problem_id', 'f1_i1')
    # Prefer the function injected by harness from the current evaluation set,
    # otherwise resolve it from dataset.csv
    problem_id = int(inputs['function']) if 'function' in inputs else None
    if problem_id is None:
        dataset_path = os.path.join(os.path.dirname(__file__), 'dataset.csv')
        if os.path.exists(dataset_path):
            with open(dataset_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['problem_id'] == problem_id_str:
                        problem_id = int(row['function'])
                        break
    if problem_id is None:
        problem_id = int(str(problem_id_str).replace('f', '').split('_')[0])

    suite = cocoex.Suite('bbob-constrained', '', f'dimensions: {dim} instance_indices:{inst} function_indices: {problem_id}')
    # pick the matching problem from the suite
    problem = next(iter(suite))

    # run DE algorithm using DEOptimizer to get stats
    de_opt = ec_mod.DEOptimizer(problem.dimension, getattr(problem, 'lower_bounds', None), getattr(problem, 'upper_bounds', None), max_evals, params={'F': 0.5, 'CR': 0.5}, controller=controller, swarm_size=50)
    # Train mode updates the DQN model; test mode only uses it
    gbest, stats = de_opt.optimize(problem, train=(mode == 'train'), seed=seed)
    gbest_f = stats['gbest_f']
    official_initial_f = stats['initial_gbest_f']  # f(x0), the official initial solution
    initial_population_best = stats['initial_population_best']
    initial_population_positions = stats['initial_population_positions']
    initial_population_fitness = stats['initial_population_fitness']
    
    # In train mode save the model (only when the controller is created internally)
    if mode == 'train' and controller is not None and hasattr(controller, 'net'):
        import torch
        model_path = os.path.join(this_dir, 'dqn_model.pt')
        torch.save(controller.net.state_dict(), model_path)
        log_fn(f"[TRAIN] Model saved to {model_path}")

    # Check the feasibility of the returned best solution.
    # cocoex bbob-constrained API:
    # - problem(x) returns only the objective value (float)
    # - problem.constraint(x) returns the constraint array (numpy.ndarray)
    # A solution is feasible when every constraint value is <= 0
    mode_str = "TRAIN" if mode == 'train' else "TEST"
    
    # Check whether the best initial-population solution is feasible
    initial_population_feasible = False
    if initial_population_positions and initial_population_fitness:
        # Index of the fittest particle in the initial population
        best_idx = int(np.argmin(initial_population_fitness))
        best_initial_x = np.array(initial_population_positions[best_idx], dtype=float)

        initial_population_feasible = constraint_violation(problem, best_initial_x) <= 1e-10
    
    # If the best initial-population solution is infeasible, use the official initial solution
    if initial_population_feasible:
        initial_best = initial_population_best
        log_fn(f"[{mode_str}] f{problem_id} Initial population best is feasible: {initial_best:.6f}")
    else:
        initial_best = official_initial_f
        log_fn(f"[{mode_str}] f{problem_id} Initial population infeasible, using official initial solution: {initial_best:.6f}")
    
    # A solution is scored only when it satisfies every constraint
    x = np.array(gbest, dtype=float)
    is_feasible = constraint_violation(problem, x) <= 1e-10
    if not is_feasible:
        gbest_f = initial_best
        log_fn(f"[{mode_str}] f{problem_id} gbest violates constraints, using initial solution")
    
    log_fn(f"[{mode_str}] f{problem_id} Final solution: feasible={is_feasible}, f={gbest_f}")

    # Compute the score (based on the best feasible solution)
    # Prefer the theoretical optimum passed in inputs, otherwise look it up in dataset.csv
    opt_val = inputs.get('opt_val', None)
    if opt_val is None:
        opt_vals = load_opt_vals()
        opt_val_key = (problem_id, inst, dim)  # problem_id is the function id (int)
        opt_val = opt_vals.get(opt_val_key, None)
    
    # Only feasible solutions receive a score
    score = compute_ri_score(initial_best, gbest_f, opt_val, is_feasible)
    
    log_fn(f"[{mode_str}] f{problem_id} Score: {score}")
    log_fn(f"[{mode_str}] f{problem_id} gbest_f: {gbest_f}")
    log_fn(f"[{mode_str}] f{problem_id} initial_best: {initial_best}")
    log_fn(f"[{mode_str}] f{problem_id} opt_val: {opt_val}")
    log_fn(f"[{mode_str}] f{problem_id} is_feasible: {is_feasible}")
    
    # Collect loss and return in train mode
    if mode == 'train':
        training_loss = controller.get_total_loss()
        sweep_return = controller.get_sweep_return()
        log_fn(f"[TRAIN] Total DQN loss: {training_loss:.6f}")
        log_fn(f"[TRAIN] Total DQN return: {sweep_return:.4f}")
        return {
            'score': score,
            'gbest_f': gbest_f,
            'initial_best': initial_best,
            'opt_val': opt_val,
            'is_feasible': is_feasible,
            'training_loss': training_loss,
            'sweep_return': sweep_return,
            'controller': controller
        }
    
    # Format "score|gbest_f|initial_best|opt_val" so report.py can parse it
    prediction = f"{score}|{gbest_f}|{initial_best}|{opt_val}|{int(is_feasible)}"

    return {
        'prediction': prediction,
        'score': score,
        'gbest_f': gbest_f,
        'initial_best': initial_best,
        'opt_val': opt_val,
        'is_feasible': is_feasible,
        'training_loss': None,
        'sweep_return': controller.get_sweep_return(),
        'controller': controller
    }