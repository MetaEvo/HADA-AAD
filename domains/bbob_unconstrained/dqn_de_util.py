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


def compute_ri_score(initial_gbest_f, gbest_f, opt_val):
    """Compute score = (initial_best - best) / (initial_best - opt).

    Where:
    - initial_best = initial_gbest_f (best value of the population after initialization)
    - best = gbest_f (best value after the optimization run)
    - opt = opt_val (theoretical optimum)

    Returns the score clipped to [0, 1].
    """
    if abs(initial_gbest_f - opt_val) < 1e-12:
        return 1.0 if gbest_f <= opt_val + 1e-12 else 0.0
    
    score = (initial_gbest_f - gbest_f) / (initial_gbest_f - opt_val)
    return max(0.0, min(1.0, score))


def run_de_and_score(inputs, log_fn=print, mode='test', controller=None, seed=None):
    """Run DQN-controlled DE and compute the RI score.
    
    Args:
        inputs: dict from domains.bbob_unconstrained.utils.format_input_dict
        Expected keys: 'problem_id','dimension','instance'
        log_fn: logging function
        mode: 'train' for training DQN (updates model), 'test' for evaluation only
        controller: optional external controller (shared across problems)
        seed: random seed for DE initialization
    
    Returns:
        dict with 'score', 'gbest_f', 'initial_gbest_f', 'opt_val',
        'training_loss', 'sweep_return' and 'controller'.  The harness turns
        these fields into the "score|gbest_f|initial_gbest_f|opt_val" row.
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
    max_evals = int(inputs.get('max_evals', max(1000, dim * 500)))

    # Extract the function index from the problem_id string (e.g. f1_i1 -> 1)
    problem_id_str = inputs.get('problem_id', 'f1_i1')
    problem_id = int(str(problem_id_str).replace('f', '').split('_')[0])

    suite = cocoex.Suite('bbob', '', f'dimensions: {dim} instance_indices:{inst} function_indices: {problem_id}')
    # pick the matching problem from the suite
    problem = next(iter(suite))

    # run DE algorithm using DEOptimizer to get stats
    de_opt = ec_mod.DEOptimizer(problem.dimension, getattr(problem, 'lower_bounds', None), getattr(problem, 'upper_bounds', None), max_evals, params={'F': 0.5, 'CR': 0.5}, controller=controller, swarm_size=40)
    # Train mode updates the DQN model; test mode only uses it
    gbest, stats = de_opt.optimize(problem, train=(mode == 'train'), seed=seed)
    gbest_f = stats['gbest_f']
    initial_gbest_f = stats['initial_gbest_f']
    
    # In train mode save the model (only when the controller is created internally)
    if mode == 'train' and controller is not None and hasattr(controller, 'net'):
        import torch
        model_path = os.path.join(this_dir, 'dqn_model.pt')
        torch.save(controller.net.state_dict(), model_path)
        log_fn(f"[TRAIN] Model saved to {model_path}")

    # Compute the RI score
    # Prefer the theoretical optimum passed in inputs, otherwise look it up in dataset.csv
    opt_val = inputs.get('opt_val', None)
    if opt_val is None:
        opt_vals = load_opt_vals()
        opt_val_key = (problem_id, inst, dim)
        opt_val = opt_vals.get(opt_val_key, None)
    
    # Use the RI scoring scheme
    score = compute_ri_score(initial_gbest_f, gbest_f, opt_val)
    
    mode_str = "TRAIN" if mode == 'train' else "TEST"
    log_fn(f"[{mode_str}] f{problem_id} Score: {score}")
    log_fn(f"[{mode_str}] f{problem_id} gbest_f: {gbest_f}")
    log_fn(f"[{mode_str}] f{problem_id} initial_gbest_f: {initial_gbest_f}")
    log_fn(f"[{mode_str}] f{problem_id} opt_val: {opt_val}")
    
    # Collect loss and return in train mode
    if mode == 'train':
        training_loss = controller.get_total_loss()
        sweep_return = controller.get_sweep_return()
        log_fn(f"[TRAIN] Total DQN loss: {training_loss:.6f}")
        log_fn(f"[TRAIN] Total DQN return: {sweep_return:.4f}")
        return {
            'score': score,
            'gbest_f': gbest_f,
            'initial_gbest_f': initial_gbest_f,
            'opt_val': opt_val,
            'training_loss': training_loss,
            'sweep_return': sweep_return,
            'controller': controller
        }
    
    # Return the full record; the harness formats it as
    # "score|gbest_f|initial_gbest_f|opt_val" for predictions.csv
    return {
        'score': score,
        'gbest_f': gbest_f,
        'initial_gbest_f': initial_gbest_f,
        'opt_val': opt_val,
        'training_loss': None,
        'sweep_return': controller.get_sweep_return(),
        'controller': controller
    }