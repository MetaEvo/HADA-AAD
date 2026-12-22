"""
MetaBox MO Domain - DQN-DE Utility
DQN-DE utility functions for multi-objective black-box optimization
"""
import os
import sys
import importlib.util
import numpy as np
from typing import Dict, Any, Optional

# Add the project path and import the global configuration
sys.path.insert(0, '/hada')
from config import set_global_seed, SEED
set_global_seed()

# Import utils
from domains.metabox_mo.utils import non_dominated_sort

# WFG with five objectives: pymoo places objective i in [0, 2 * (i + 1)]
M_EXPECTED = 5
Z_IDEAL_RAW = np.zeros(M_EXPECTED, dtype=float)
Z_NADIR_RAW = np.arange(1, M_EXPECTED + 1, dtype=float) * 2.0
HV_REF_NORM = 1.1 ** M_EXPECTED


def run_de_and_score(inputs: Dict, log_fn=None, mode='train', controller=None, seed=None) -> str:
    """
    Run DE and compute the multi-objective optimization score

    Args:
        inputs: dict containing problem_id and related fields
        log_fn: logging function
        mode: 'train' or 'test'
        controller: optional external controller (shared across problems)
        seed: random seed for DE initialization

    Returns:
        dict whose 'prediction' string is "score|hypervolume|n_solutions"
    """
    problem_id = inputs.get('problem_id', 'unknown')

    if log_fn:
        log_fn(f"[{mode.upper()}] {problem_id} Running multi-objective DE optimization...")

    # Dynamically load the DE module and the DQN controller (same as bbob_constrained)
    this_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'metabbo')
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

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

    # Create the MetaBox MO problem
    problem = create_metabox_mo_problem(inputs)

    # Run DQN-DE
    result = run_dqn_de_mo(problem, ec_mod, controller, log_fn, mode, seed=seed)

    # Format: score|hv|n_solutions
    score = result.get('score', 0.0)
    hv = result.get('hypervolume', 0.0)
    n_solutions = result.get('n_solutions', 0)

    return {
        'prediction': f"{score}|{hv}|{n_solutions}",
        'score': score,
        'hypervolume': hv,
        'n_solutions': n_solutions,
        'controller': controller
    }


class PymooWFGWrapper:
    """
    Wrapper for pymoo standard WFG problems to match MetaBox problem interface
    
    IMPORTANT: 
    - WFG1-WFG9 are separate classes in pymoo
    - M=5 objectives, D=28 dimensions (k=8, l=20)
    - Input bounds: xl=[0]*D, xu=[2, 4, 6, ..., 2*(i+1)] (pymoo's actual bounds)
    """
    def __init__(self, wfg_class, problem_id, n_var=28, n_obj=5, k=8, l=20):
        self.wfg = wfg_class(n_var=n_var, n_obj=n_obj, k=k, l=l)
        self.problem_id = problem_id
        self.dim = n_var
        self.n_var = n_var
        self.n_obj = n_obj
        self.k = k
        self.l = l
        # Use actual bounds from pymoo WFG
        self.lb = self.wfg.xl
        self.ub = self.wfg.xu
    
    def func(self, x):
        """
        Evaluate WFG problem
        
        Args:
            x: 2D array [NP, dim] with values in [xl, xu]
        
        Returns:
            2D array [NP, n_obj] with objective values
        """
        # Ensure 2D array
        if x.ndim == 1:
            x = x.reshape(1, -1)
        
        return self.wfg.evaluate(x)


def create_metabox_mo_problem(inputs: Dict) -> Optional[Any]:
    """
    Create a MetaBox MO pymoo standard WFG problem instance

    WFG multi-objective problems (WFG1-9, 28 dimensions, 5 objectives)
    - dim = 28
    - n_obj = 5
    - k = 8 (position parameters)
    - l = 20 (distance parameters)
    - difficulty split:
      - train: WFG1, WFG4, WFG7
      - test: WFG2, WFG3, WFG5, WFG6, WFG8, WFG9
    """
    # 1. Parse the problem information from inputs
    problem_id = inputs.get('problem_id', '')
    suite = str(inputs.get('suite', 'wfg')).lower()
    instance = int(inputs.get('instance', 0))
    dimension = inputs.get('dimension', 28)
    n_objectives = inputs.get('n_objectives', 5)

    # 2. Import the pymoo standard WFG problems
    from pymoo.problems.many.wfg import WFG1, WFG2, WFG3, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9
    
    # WFG parameters
    M = n_objectives  # 5 objectives
    k = 8             # 8 position parameters
    l = 20            # 20 distance parameters
    D = k + l         # 28 dimensions
    
    wfg_classes = [WFG1, WFG2, WFG3, WFG4, WFG5, WFG6, WFG7, WFG8, WFG9]
    
    # 3. Resolve the problem from the instance index
    # instance 0-8: WFG1-9
    # train: WFG1, WFG4, WFG7 (instance 0, 3, 6)
    # test: WFG2, WFG5, WFG8 (instance 1, 4, 7)
    if instance >= len(wfg_classes):
        raise ValueError(f"instance index {instance} is out of range for WFG1-9")
    wfg_class = wfg_classes[instance]
    return PymooWFGWrapper(
        wfg_class=wfg_class,
        problem_id=instance + 1,
        n_var=D,
        n_obj=M,
        k=k,
        l=l
    )


def run_dqn_de_mo(problem: Any, ec_mod: Any, controller,
                   log_fn=None, mode: str = 'train', seed=None) -> Dict:
    """
    Run DQN-DE for multi-objective optimization

    Uses DE to optimize, then computes the hypervolume of the final population
    """
    mode_str = "TRAIN" if mode == 'train' else "TEST"

    # Get the problem dimension
    dim = getattr(problem, 'dim', None) or getattr(problem, 'n_var', 30)
    max_evals = 2000

    # Get the bounds
    lower_bounds = getattr(problem, 'lb', None)
    upper_bounds = getattr(problem, 'ub', None)

    if lower_bounds is None:
        lower_bounds = np.zeros(dim, dtype=float)
    else:
        lower_bounds = np.asarray(lower_bounds, dtype=float)
    
    if upper_bounds is None:
        upper_bounds = np.ones(dim, dtype=float)
    else:
        upper_bounds = np.asarray(upper_bounds, dtype=float)

    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'metabbo', 'dqn_model.pt')

    # Use DEOptimizer
    de_opt = ec_mod.DEOptimizer(
        dim,
        lower_bounds,
        upper_bounds,
        max_evals,
        params={'F': 0.5, 'CR': 0.5},
        controller=controller,
        swarm_size=50
    )

    # Run the DE optimization once
    gbest, stats = de_opt.optimize(problem, train=(mode == 'train'), seed=seed)
    
    # Model saving is handled centrally by harness.py after each sweep, not here

    # Collect the archive returned by the algorithm (archive_positions is a required key)
    archive_positions = stats['archive_positions']

    if log_fn:
        log_fn(f"[{mode_str}] Archive size: {len(archive_positions)}")

    # Evaluate every archived solution
    objectives = []
    for x in archive_positions:
        x_arr = np.asarray(x, dtype=float)
        # CRITICAL: MetaBox problem.func expects a 2D array [NP, dim]
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        obj_vector = problem.func(x_arr)
        # Convert back to 1D for a single solution
        obj_vector = np.array(obj_vector)
        if obj_vector.ndim == 2 and obj_vector.shape[0] == 1:
            obj_vector = obj_vector[0]
        obj_vector = obj_vector.flatten()
        if len(obj_vector) != M_EXPECTED:
            raise ValueError(
                f"problem.func returned {len(obj_vector)} objectives, expected {M_EXPECTED}"
            )
        objectives.append(obj_vector)

    if log_fn:
        log_fn(f"[{mode_str}] Evaluated {len(objectives)} solutions")

    objectives = np.array(objectives)

    # Extract the Pareto front
    if len(objectives) == 0:
        raise ValueError(
            "archive_positions is empty for this problem, the algorithm returned no evaluated solution"
        )

    # Non-dominated sort to obtain the Pareto front
    fronts, _ = non_dominated_sort(objectives)

    if len(fronts) == 0 or len(fronts[0]) == 0:
        raise ValueError(
            f"non-dominated sort returned an empty front for {len(objectives)} archived solutions"
        )

    pareto_front = objectives[fronts[0]]

    if log_fn:
        log_fn(f"[{mode_str}] Pareto front size: {len(pareto_front)}")

    # WFG normalization with the theoretical ideal/nadir points.
    # pymoo WFG with M objectives puts objective i in [0, 2 * (i + 1)]
    if log_fn:
        log_fn(f"[{mode_str}] Using pymoo WFG ideal/nadir for M={M_EXPECTED}")

    # Normalize the Pareto front
    delta = Z_NADIR_RAW - Z_IDEAL_RAW
    pareto_front_norm = (pareto_front - Z_IDEAL_RAW) / delta

    # Compute HV in the normalized space
    from pymoo.indicators.hv import HV
    hv_ref = np.ones(M_EXPECTED) * 1.1
    hv_indicator = HV(ref_point=hv_ref)
    raw_hv = hv_indicator(pareto_front_norm)

    # Normalize HV: divide by 1.1^M so the score lies in [0, 1]
    hv = raw_hv / HV_REF_NORM

    if log_fn:
        log_fn(f"[{mode_str}] Normalized HV: {hv:.6f} (Raw HV={raw_hv:.4f})")
        log_fn(f"[{mode_str}] WFG ideal (raw): {Z_IDEAL_RAW}")
        log_fn(f"[{mode_str}] WFG nadir (raw): {Z_NADIR_RAW}")
        log_fn(f"[{mode_str}] HV ref (normalized): {hv_ref}")

    # Score = normalized HV (range [0, 1])
    score = hv

    if log_fn:
        log_fn(f"[{mode_str}] Score: {score:.6f} (Normalized HV)")

    result = {
        'score': score,
        'hypervolume': hv,
        'n_solutions': len(pareto_front),
    }

    # Collect loss and return in train mode
    if mode == 'train':
        training_loss = controller.get_total_loss()
        sweep_return = controller.get_sweep_return()
        result['training_loss'] = training_loss
        result['sweep_return'] = sweep_return
        if log_fn:
            log_fn(f"[TRAIN] Total DQN loss: {training_loss:.6f}")
            log_fn(f"[TRAIN] Total DQN return: {sweep_return:.4f}")

    return result