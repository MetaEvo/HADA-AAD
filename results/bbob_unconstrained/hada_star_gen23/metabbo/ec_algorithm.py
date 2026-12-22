"""Differential Evolution optimizer for cocoex problems.

This module provides a `DEOptimizer` class that is controlled by a DQN agent
for hyperparameter optimization. The algorithm accepts an optional `controller`
object implementing the ParamController interface to allow dynamic parameter
adjustment (F, CR).
"""

from typing import Optional, Dict, Any, Tuple
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SEED

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    from shade_core import ShadeOptimizer
except Exception:  # pragma: no cover - fallback keeps the module importable
    ShadeOptimizer = None


def evaluate_problem(problem, x):
    """Evaluate problem, handling both MetaBox (problem.func) and cocoex (problem(x)) styles."""
    if not isinstance(x, np.ndarray):
        x = np.asarray(x, dtype=float)
    
    if hasattr(problem, 'func'):
        # MetaBox style: use problem.func(x), which REQUIRES 2D input [NP, dim]
        if x.ndim == 1:
            x = x.reshape(1, -1)
        result = problem.func(x)
        return float(np.mean(np.array(result).flatten()))
    else:
        # cocoex style: problem(x)
        return float(problem(x))


class _BaselineDEOptimizer:
    """Legacy fixed-F/CR DE with staged direction-set polish (kept as reference).

    The controller outputs F and CR parameters dynamically during optimization.
    This class is not used by the harness any more; the public `DEOptimizer`
    below is the SHADE / L-SHADE subclass.
    """
    def __init__(self, dim: int, lower_bounds, upper_bounds, max_evals: int,
                 params: Optional[Dict[str, Any]] = None, controller=None,
                 swarm_size: int = None):
        self.dim = int(dim)
        if lower_bounds is not None:
            self.lower_bounds = np.asarray(lower_bounds, dtype=float)
            if self.lower_bounds.ndim == 0:
                self.lower_bounds = np.full(self.dim, float(self.lower_bounds))
        else:
            self.lower_bounds = -5.0 * np.ones(self.dim)
        
        if upper_bounds is not None:
            self.upper_bounds = np.asarray(upper_bounds, dtype=float)
            if self.upper_bounds.ndim == 0:
                self.upper_bounds = np.full(self.dim, float(self.upper_bounds))
        else:
            self.upper_bounds = 5.0 * np.ones(self.dim)
        
        self.max_evals = int(max_evals)
        self.params = dict(params) if params is not None else {}
        self.controller = controller
        self.stats = {}
        self.pop_size = swarm_size if swarm_size is not None else max(10, 5 * self.dim)
        self.F = float(self.params.get('F', 0.5))
        self.CR = float(self.params.get('CR', 0.5))

    def _direction_set_polish(self, problem, x0, f0, budget, rng):
        """Powell-style direction-set local search on the incumbent.

        Moves are made in a normalized [0, 1]^dim box so the search is scale
        invariant. Directions start as the coordinate axes and are
        progressively replaced by accepted displacement (conjugate)
        directions. Unlike axis-aligned coordinate search this lets the
        refinement run along rotated ridges and curved valleys, which is where
        f16 (Weierstrass) hides its remaining gap. Only strictly improving
        moves are accepted, so the incumbent can never regress.
        """
        lb = self.lower_bounds
        ub = self.upper_bounds
        span = ub - lb
        span_safe = np.where(span > 0, span, 1.0)
        n = self.dim
        x = np.clip(np.asarray(x0, dtype=float), lb, ub)
        y = (x - lb) / span_safe
        fy = float(f0)

        def to_x(yv):
            return np.clip(lb + np.clip(yv, 0.0, 1.0) * span_safe, lb, ub)

        dirs = np.eye(n)
        step = 0.1
        used = 0
        min_step = 1e-8
        while used < budget and step > min_step:
            y_begin = y.copy()
            f_begin = fy
            gains = []
            for k in range(n):
                if used >= budget:
                    break
                u = dirs[k]
                gain = 0.0
                # Probe both signs and keep the better one if either improves.
                y_p = np.clip(y + step * u, 0.0, 1.0)
                f_p = evaluate_problem(problem, to_x(y_p))
                used += 1
                if used < budget:
                    y_m = np.clip(y - step * u, 0.0, 1.0)
                    f_m = evaluate_problem(problem, to_x(y_m))
                    used += 1
                else:
                    y_m, f_m = None, np.inf
                if f_p <= fy and f_p <= f_m:
                    sign, y_win, f_win = 1.0, y_p, f_p
                elif f_m < fy:
                    sign, y_win, f_win = -1.0, y_m, f_m
                else:
                    gains.append(0.0)
                    continue
                if f_win < fy:
                    gain += fy - f_win
                    y, fy = y_win, f_win
                    # Brief expansion along the successful direction.
                    for _ in range(2):
                        if used >= budget:
                            break
                        y_next = np.clip(y + sign * step * u, 0.0, 1.0)
                        f_next = evaluate_problem(problem, to_x(y_next))
                        used += 1
                        if f_next < fy:
                            gain += fy - f_next
                            y, fy = y_next, f_next
                        else:
                            break
                gains.append(gain)

            delta = y - y_begin
            if fy < f_begin and used < budget:
                norm = float(np.linalg.norm(delta))
                if norm > 1e-10:
                    new_dir = delta / norm
                    worst = int(np.argmin(gains)) if len(gains) == n else 0
                    dirs[worst] = new_dir
                    # Classic Powell extra step along the fresh conjugate dir.
                    if used < budget:
                        y_try = np.clip(y + step * new_dir, 0.0, 1.0)
                        f_try = evaluate_problem(problem, to_x(y_try))
                        used += 1
                        if f_try < fy:
                            y, fy = y_try, f_try
            if fy >= f_begin:
                # The whole sweep failed to improve: shrink the poll radius.
                step *= 0.5
        return to_x(y), fy, used

    def optimize(self, problem, x0=None, train=True, seed=None) -> Tuple[list, Dict[str, Any]]:
        if self.controller is not None:
            self.controller.reset({'dim': self.dim, 'lower': self.lower_bounds, 'upper': self.upper_bounds, 'max_evals': self.max_evals})

        pop_size = self.pop_size
        lb = self.lower_bounds
        ub = self.upper_bounds
        span = ub - lb
        span_safe = np.where(span > 0, span, 1.0)
        # The evaluation budget is split between the DE stages and the
        # interleaved polish chunks defined in the main loop below.
        # L2: stage-wise hybrid -- the reserved polish budget is split into k
        # chunks that alternate with DE segments instead of being spent in one
        # terminal polish. This gives f16 (validate: rotated rugged Weierstrass
        # basin) more than one endgame pass along its valleys, while leaving
        # ~88% of the budget to the DE that f10/f11/f15 need.
        polish_budget = int(min(max(2 * self.dim, 0.05 * self.max_evals),
                                0.12 * self.max_evals))
        polish_budget = max(0, min(int(polish_budget), self.max_evals - pop_size))
        n_stages = 3
        # Budget after the initial population, split into k DE chunks and k
        # polish chunks. The cumulative targets below are absolute total-eval
        # counts (they include the polish that precedes each DE segment).
        de_budget = max(1, self.max_evals - pop_size - polish_budget)
        de_stage = max(1, de_budget // n_stages)
        polish_chunk = max(0, polish_budget // n_stages)
        stage_de_targets = []
        t = pop_size
        for s in range(n_stages):
            t += de_stage
            stage_de_targets.append(int(min(t, self.max_evals)))
            t += polish_chunk
        # The final DE stage stops one polish chunk short of the budget so the
        # last polish still has a reserved tail to run.
        stage_de_targets[-1] = int(self.max_evals - polish_chunk)
        search_limit = stage_de_targets[0]
        
        effective_seed = seed if seed is not None else SEED
        rng = np.random.RandomState(effective_seed)

        # Initialize population - uniform random initialization
        pop = rng.uniform(lb, ub, (pop_size, self.dim))
        
        # Evaluate initial population
        evals = 0
        fitness = np.full(pop_size, np.inf)
        
        for i in range(pop_size):
            if evals >= self.max_evals:
                break
            fitness[i] = evaluate_problem(problem, pop[i])
            evals += 1

        # Track best
        best_idx = int(np.argmin(fitness))
        gbest_f = float(fitness[best_idx])
        gbest = pop[best_idx].copy()
        
        initial_gbest_f = float(gbest_f)
        initial_population_positions = pop.copy()
        initial_population_fitness = fitness.copy()

        # Main loop: stage-wise DE / polish alternation (L2).
        iteration = 0
        done = False
        stage_idx = 0
        polish_remaining = polish_budget
        search_limit = stage_de_targets[0]
        
        while evals < self.max_evals:
            # Stage boundary: the current DE segment is exhausted, so run one
            # polish chunk and advance to the next DE stage. This is the L2
            # alternation: DE -> polish -> DE -> polish -> DE -> polish.
            if evals >= search_limit:
                if polish_remaining > 0:
                    # On the last stage boundary use whatever polish budget is
                    # left, so the total polish spend matches polish_budget.
                    if stage_idx + 1 >= n_stages:
                        cap = polish_remaining
                    else:
                        cap = min(polish_remaining, polish_chunk)
                    chunk = int(cap)
                    remaining = self.max_evals - evals
                    chunk = int(min(chunk, remaining)) if remaining > 0 else 0
                    if chunk > 0:
                        new_gbest, new_gbest_f, used = self._direction_set_polish(
                            problem, gbest, gbest_f, chunk, rng)
                        evals += used
                        polish_remaining -= used
                        if np.isfinite(new_gbest_f) and new_gbest_f < gbest_f:
                            gbest_f = float(new_gbest_f)
                            gbest = np.asarray(new_gbest, dtype=float)
                            # Feed the refined incumbent back into the DE
                            # population so the next stage builds on it.
                            worst = int(np.argmax(fitness))
                            pop[worst] = gbest.copy()
                            fitness[worst] = gbest_f
                if stage_idx + 1 < n_stages:
                    stage_idx += 1
                    search_limit = stage_de_targets[stage_idx]
                    if search_limit <= evals:
                        search_limit = min(self.max_evals,
                                           max(evals, stage_de_targets[-1]))
                else:
                    break
                continue

            iteration += 1
            params = dict(self.params)
            if self.controller is not None:
                obs = {'iteration': iteration, 'evals': evals, 'gbest_f': gbest_f, 
                       'initial_gbest_f': initial_gbest_f, 'max_evals': self.max_evals}
                step_params = self.controller.step(obs)
                if isinstance(step_params, dict):
                    params.update(step_params)
            
            F = float(params.get('F', self.F))
            CR = float(params.get('CR', self.CR))
            
            prev_gbest_f = gbest_f
            
            # Generate trial vectors
            new_pop = np.copy(pop)
            for i in range(pop_size):
                # Tournament selection (tournsize=3, does NOT exclude current individual)
                candidates = [idx for idx in range(pop_size) if idx != i]
                if len(candidates) < 3:
                    indices = list(range(pop_size))
                else:
                    indices = rng.choice(candidates, size=3, replace=False)
                
                a, b, c = pop[indices[0]], pop[indices[1]], pop[indices[2]]
                
                # Mutation and crossover
                j_rand = rng.randint(0, self.dim)
                for j in range(self.dim):
                    if rng.random() < CR or j == j_rand:
                        new_pop[i, j] = a[j] + F * (b[j] - c[j])
                
                # Boundary handling: clip
                new_pop[i] = np.clip(new_pop[i], lb, ub)
            
            # Evaluate trial vectors
            for i in range(pop_size):
                if evals >= search_limit:
                    done = True
                    break
                trial_f = evaluate_problem(problem, new_pop[i])
                evals += 1
                
                # Greedy selection
                if trial_f < fitness[i]:
                    pop[i] = new_pop[i].copy()
                    fitness[i] = trial_f
                    if trial_f < gbest_f:
                        gbest_f = trial_f
                        gbest = new_pop[i].copy()
            
            # Compute reward: 1 if improved, 0 otherwise
            improved = 1.0 if gbest_f < prev_gbest_f else 0.0
            
            # Store transition in controller's replay buffer (only during training)
            if self.controller is not None and train:
                next_obs = {'iteration': iteration, 'evals': evals, 'gbest_f': gbest_f, 
                           'initial_gbest_f': initial_gbest_f, 'max_evals': self.max_evals}
                is_done = (evals >= search_limit)
                if hasattr(self.controller, 'store_reward'):
                    self.controller.store_reward(improved, next_obs, is_done)
            
            done = (evals >= search_limit)

        # Safety net: if any polish budget survived the staged loop (e.g. a
        # stage boundary was skipped), spend it on a terminal polish of the
        # incumbent here. The staged loop normally consumes it first.
        # Endgame: spend the reserved budget on a direction-set polish of the
        # incumbent. Only accepted improvements are kept, so saturated problems
        # (f3/f6/f7/f9) cannot regress, while the non-axis-aligned moves give
        # f16 a chance to follow its rotated valleys the last stretch to the
        # optimum.
        if polish_remaining > 0 and evals < self.max_evals:
            remaining = self.max_evals - evals
            budget = int(min(remaining, polish_remaining))
            if budget > 0:
                new_gbest, new_gbest_f, used = self._direction_set_polish(
                    problem, gbest, gbest_f, budget, rng)
                evals += used
                if np.isfinite(new_gbest_f) and new_gbest_f < gbest_f:
                    gbest_f = float(new_gbest_f)
                    gbest = np.asarray(new_gbest, dtype=float)

        self.stats = {
            'gbest': gbest.tolist(),
            'gbest_f': float(gbest_f),
            'evals': int(evals),
            'iterations': int(iteration),
            'initial_gbest_f': initial_gbest_f,
            'initial_population_best': float(initial_population_fitness[best_idx]),
            'initial_population_positions': initial_population_positions.tolist(),
            'initial_population_fitness': initial_population_fitness.tolist(),
        }
        return gbest.tolist(), self.stats


_SHADE_CORE = ShadeOptimizer


if ShadeOptimizer is not None:
    class DEOptimizer(ShadeOptimizer):
        """Public optimizer: SHADE / L-SHADE core (gen_10 mechanism).

        The historical constructor signature is preserved; `swarm_size` maps
        onto SHADE's initial population size and the controller only sets the
        centre of the F / CR sampling distributions.
        """
        def __init__(self, dim: int, lower_bounds, upper_bounds, max_evals: int,
                     params: Optional[Dict[str, Any]] = None, controller=None,
                     swarm_size: int = None):
            super().__init__(dim, lower_bounds, upper_bounds, max_evals,
                             params=params, controller=controller,
                             pop_size=swarm_size)
else:
    # Defensive fallback: the public symbol must always be constructible.
    DEOptimizer = _BaselineDEOptimizer
