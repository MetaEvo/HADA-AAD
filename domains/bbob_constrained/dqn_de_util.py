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


FEASIBILITY_TOL = 1e-10


def constraint_violation(problem, x):
    """Sum positive violations. An invalid constraint evaluation is an error."""
    if not np.isfinite(x).all():
        raise ValueError("Non-finite candidate position")
    g = np.asarray(problem.constraint(x), dtype=float).ravel()
    if not g.size or not np.isfinite(g).all():
        raise ValueError("Missing or non-finite constraint values")
    return float(np.maximum(g, 0.0).sum())


def initial_reference(problem, positions, fitness):
    """Return the best feasible initial objective, or COCO's feasible fallback."""
    positions = np.asarray(positions, dtype=float)
    fitness = np.asarray(fitness, dtype=float)
    if (positions.ndim != 2 or not len(positions) or
            positions.shape[1] != problem.dimension or fitness.shape != (len(positions),)):
        raise ValueError("Invalid initial population or mismatched fitness array")

    feasible = [f for x, f in zip(positions, fitness)
                if constraint_violation(problem, x) <= FEASIBILITY_TOL]
    if feasible:
        if not np.isfinite(feasible).all():
            raise ValueError("Non-finite initial objective")
        return float(min(feasible))

    x0 = np.asarray(problem.initial_solution, dtype=float)
    if x0.shape != (problem.dimension,) or constraint_violation(problem, x0) > FEASIBILITY_TOL:
        raise ValueError("Expected a feasible COCO initial solution")
    f0 = float(problem(x0))
    if not math.isfinite(f0):
        raise ValueError("Non-finite objective at COCO's initial solution")
    return f0


def compute_ri_score(initial_gbest_f, gbest_f, opt_val, is_feasible=True):
    """Relative improvement from the feasible reference, clipped to [0, 1]."""
    if not is_feasible:
        return 0.0
    if opt_val is None or not all(map(math.isfinite, (initial_gbest_f, gbest_f, opt_val))):
        raise ValueError("Constrained RI requires finite objective and optimum values")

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
        dict with a test prediction "score|gbest_f|initial_best|opt_val|is_feasible"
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

    # Reserve one objective call for the fallback. Constraint checks cost no FEs.
    de_opt = ec_mod.DEOptimizer(
        problem.dimension, getattr(problem, 'lower_bounds', None),
        getattr(problem, 'upper_bounds', None), max_evals - 1,
        params={'F': 0.5, 'CR': 0.5}, controller=controller, swarm_size=50,
    )
    # Train mode updates the DQN model; test mode only uses it
    gbest, stats = de_opt.optimize(problem, train=(mode == 'train'), seed=seed)
    gbest_f = float(stats['gbest_f'])
    initial_best = initial_reference(
        problem, stats['initial_population_positions'], stats['initial_population_fitness']
    )
    is_feasible = constraint_violation(problem, np.asarray(gbest, dtype=float)) <= FEASIBILITY_TOL

    # In train mode save the model (only when the controller is created internally)
    if mode == 'train' and controller is not None and hasattr(controller, 'net'):
        import torch
        model_path = os.path.join(this_dir, 'dqn_model.pt')
        torch.save(controller.net.state_dict(), model_path)
        log_fn(f"[TRAIN] Model saved to {model_path}")

    mode_str = "TRAIN" if mode == 'train' else "TEST"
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
    
    # Include feasibility separately from the returned objective.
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