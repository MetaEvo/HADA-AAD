"""SHADE / L-SHADE core optimizer.

Success-history adaptive differential evolution with current-to-pbest/1
mutation, an external archive, linear population-size reduction (L-SHADE),
stagnation restarts, and an accept-only terminal polish.

The controller only sets the *centre* of the F / CR sampling distributions,
so a weak learned policy cannot switch the SHADE adaptation off.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from config import SEED
except Exception:  # pragma: no cover - config is expected to exist
    SEED = 42


def evaluate_problem(problem, x):
    """Evaluate a decision vector, handling MetaBox and cocoex styles."""
    if not isinstance(x, np.ndarray):
        x = np.asarray(x, dtype=float)

    if hasattr(problem, 'func'):
        # MetaBox style: problem.func requires 2D input [NP, dim].
        if x.ndim == 1:
            x = x.reshape(1, -1)
        result = problem.func(x)
        return float(np.mean(np.array(result).flatten()))

    # cocoex style: problem(x)
    return float(problem(x))


class ShadeOptimizer:
    """SHADE / L-SHADE differential evolution with a DQN-set F/CR centre."""

    def __init__(self, dim, lower_bounds, upper_bounds, max_evals,
                 params=None, controller=None, pop_size=None):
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
        self.pop_size = int(pop_size) if pop_size is not None else max(10, 5 * self.dim)
        self.F = float(self.params.get('F', 0.5))
        self.CR = float(self.params.get('CR', 0.5))
        self.stats = {}

    def _reflect(self, x):
        """Reflect out-of-bounds coordinates back into the feasible box."""
        lb = self.lower_bounds
        ub = self.upper_bounds
        span = ub - lb
        span = np.where(span > 0.0, span, 1.0)
        y = (np.asarray(x, dtype=float) - lb) % (2.0 * span)
        y = np.where(y > span, 2.0 * span - y, y)
        return np.clip(lb + y, lb, ub)

    def _terminal_polish(self, problem, x0, f0, budget, rng):
        """Accept-only endgame refinement: (1+1)-ES then pattern search.

        Works in the normalised [0, 1]^dim box so it is scale invariant, and
        only strictly improving moves are accepted, so saturated problems
        cannot regress while rotated rugged valleys (f16) get followed.
        """
        lb = self.lower_bounds
        ub = self.upper_bounds
        span = ub - lb
        span = np.where(span > 0.0, span, 1.0)
        dim = self.dim
        x = np.clip(np.asarray(x0, dtype=float), lb, ub)
        y = (x - lb) / span
        fy = float(f0)
        used = 0
        budget = int(max(0, budget))

        def to_x(yv):
            return np.clip(lb + np.clip(yv, 0.0, 1.0) * span, lb, ub)

        # Phase 1: (1+1)-ES with 1/5 success-rule step-size control.
        es_budget = budget // 2
        sigma = 0.05
        succ = 0
        cnt = 0
        while used < es_budget:
            d = rng.normal(size=dim)
            norm = float(np.linalg.norm(d))
            if norm < 1e-12:
                used += 1
                continue
            d = d / norm
            y_try = np.clip(y + sigma * d, 0.0, 1.0)
            f_try = evaluate_problem(problem, to_x(y_try))
            used += 1
            cnt += 1
            if f_try < fy:
                y, fy = y_try, f_try
                succ += 1
            if cnt >= 5:
                rate = succ / float(cnt)
                sigma *= 1.4 if rate > 0.2 else 0.85
                sigma = float(min(max(sigma, 1e-8), 0.25))
                succ = 0
                cnt = 0

        # Phase 2: coordinate pattern search with the remaining budget.
        step = 0.05
        while used < budget and step > 1e-8:
            improved = False
            for k in range(dim):
                if used >= budget:
                    break
                u = np.zeros(dim)
                u[k] = 1.0
                for sign in (1.0, -1.0):
                    if used >= budget:
                        break
                    y_try = np.clip(y + sign * step * u, 0.0, 1.0)
                    f_try = evaluate_problem(problem, to_x(y_try))
                    used += 1
                    if f_try < fy:
                        y, fy = y_try, f_try
                        improved = True
                        break
            if not improved:
                step *= 0.5

        return to_x(y), float(fy), used

    def optimize(self, problem, x0=None, train=True, seed=None):
        """Run SHADE and return (gbest, stats)."""
        if self.controller is not None:
            self.controller.reset({
                'dim': self.dim,
                'lower': self.lower_bounds,
                'upper': self.upper_bounds,
                'max_evals': self.max_evals,
            })

        lb = self.lower_bounds
        ub = self.upper_bounds
        span = ub - lb
        span = np.where(span > 0.0, span, 1.0)
        dim = self.dim
        max_evals = self.max_evals
        rng = np.random.RandomState(seed if seed is not None else SEED)

        # Reserve a tail of the budget for the accept-only terminal polish.
        polish_budget = int(min(max(2 * dim, 0.04 * max_evals), 0.12 * max_evals))
        polish_budget = max(0, min(polish_budget, max_evals - self.pop_size))
        search_limit = max(1, max_evals - polish_budget)

        NP_init = max(4, int(self.pop_size))
        NP_min = max(4, int(np.ceil(NP_init / 8.0)))
        H = 8
        mem_F = np.full(H, 0.5)
        mem_CR = np.full(H, 0.5)
        mem_pos = 0
        archive_max = NP_init
        archive = []

        pop = rng.uniform(lb, ub, (NP_init, dim))
        fitness = np.full(NP_init, np.inf)
        evals = 0
        for i in range(NP_init):
            if evals >= max_evals:
                break
            fitness[i] = evaluate_problem(problem, pop[i])
            evals += 1

        best_idx = int(np.argmin(fitness))
        gbest_f = float(fitness[best_idx])
        gbest = pop[best_idx].copy()

        initial_gbest_f = float(gbest_f)
        initial_population_positions = pop.copy()
        initial_population_fitness = fitness.copy()

        stall = 0
        stall_limit = max(8, int(30 * dim / max(1, NP_init)) + 6)
        restarts = 0
        restart_sigma = 0.5
        max_restarts = 6
        iteration = 0

        while evals < search_limit and len(pop) > 0:
            iteration += 1
            prev_gbest_f = gbest_f

            # --- L-SHADE linear population-size reduction ----------------
            frac_done = min(1.0, evals / float(max(1, search_limit)))
            target = int(round((NP_min - NP_init) * frac_done + NP_init))
            target = max(NP_min, min(target, len(pop)))
            if target < len(pop):
                order = np.argsort(fitness)
                pop = pop[order[:target]].copy()
                fitness = fitness[order[:target]].copy()
                if archive_max > len(pop):
                    archive_max = len(pop)
                while len(archive) > archive_max:
                    archive.pop(int(rng.randint(len(archive))))

            NP = len(pop)

            # --- controller sets only the F / CR centre -------------------
            # The success-history mean stays in the loop no matter what the
            # learned policy says, so a weak DQN cannot switch SHADE's
            # self-adaptation off; it only shifts the centre of the sampling
            # distributions (blended with the memory mean once it exists).
            if mem_pos > 0:
                F_mem = float(np.mean(mem_F))
                CR_mem = float(np.mean(mem_CR))
            else:
                F_mem = self.F
                CR_mem = self.CR
            F_centre = F_mem
            CR_centre = CR_mem
            if self.controller is not None:
                obs = {
                    'iteration': iteration,
                    'evals': evals,
                    'gbest_f': gbest_f,
                    'initial_gbest_f': initial_gbest_f,
                    'max_evals': self.max_evals,
                    'pop_frac': NP / float(NP_init),
                    'stall': stall,
                    'stall_limit': stall_limit,
                }
                step_params = self.controller.step(obs)
                if isinstance(step_params, dict):
                    F_centre = float(step_params.get('F', F_centre))
                    CR_centre = float(step_params.get('CR', CR_centre))
            F_centre = float(np.clip(F_centre, 0.05, 1.0))
            CR_centre = float(np.clip(CR_centre, 0.0, 1.0))

            # --- current-to-pbest/1 mutation ------------------------------
            order = np.argsort(fitness)
            p_size = max(2, int(0.11 * NP))
            pbest_pool = order[:min(p_size, NP)]

            if archive:
                pool = np.vstack([pop, np.asarray(archive)])
            else:
                pool = pop
            n_pool = pool.shape[0]

            F_used = np.zeros(NP)
            CR_used = np.zeros(NP)
            trials = np.empty_like(pop)

            for i in range(NP):
                F_i = F_centre + 0.1 * rng.standard_cauchy()
                F_i = float(np.clip(F_i, 0.05, 1.2))
                if F_i > 1.0:
                    F_i = 1.0
                CR_i = float(np.clip(CR_centre + 0.1 * rng.randn(), 0.0, 1.0))
                F_used[i] = F_i
                CR_used[i] = CR_i

                r1 = int(rng.randint(NP - 1))
                if r1 >= i:
                    r1 += 1

                if n_pool > NP and rng.random() < 0.5:
                    x_r2 = pool[NP + int(rng.randint(n_pool - NP))]
                else:
                    x_r2 = pool[int(rng.randint(NP))]

                pb = pbest_pool[int(rng.randint(pbest_pool.shape[0]))]
                mutant = pop[i] + F_i * (pop[pb] - pop[i]) + F_i * (pop[r1] - x_r2)
                mutant = self._reflect(mutant)

                trial = pop[i].copy()
                j_rand = int(rng.randint(dim))
                for j in range(dim):
                    if rng.random() < CR_i or j == j_rand:
                        trial[j] = mutant[j]
                trials[i] = trial

            # --- greedy selection + archive of replaced parents ----------
            successes = []
            new_pop = pop.copy()
            new_fitness = fitness.copy()
            for i in range(NP):
                if evals >= search_limit:
                    break
                f_trial = evaluate_problem(problem, trials[i])
                evals += 1
                if f_trial < fitness[i]:
                    archive.append(pop[i].copy())
                    if len(archive) > archive_max:
                        archive.pop(int(rng.randint(len(archive))))
                    new_pop[i] = trials[i]
                    new_fitness[i] = f_trial
                    successes.append((F_used[i], CR_used[i], fitness[i] - f_trial))
                    if f_trial < gbest_f:
                        gbest_f = float(f_trial)
                        gbest = trials[i].copy()
            pop = new_pop
            fitness = new_fitness

            # --- success-history F / CR memory (weighted Lehmer means) -----
            if successes:
                w = np.array([max(s[2], 1e-12) for s in successes], dtype=float)
                sF = np.array([s[0] for s in successes], dtype=float)
                sCR = np.array([s[1] for s in successes], dtype=float)
                w = w / float(np.sum(w))
                denom_f = float(np.sum(w * sF))
                denom_cr = float(np.sum(w * sCR))
                if denom_f > 1e-12:
                    mem_F[mem_pos] = float(np.clip(
                        np.sum(w * sF * sF) / denom_f, 0.05, 1.0))
                if denom_cr > 1e-12:
                    mem_CR[mem_pos] = float(np.clip(
                        np.sum(w * sCR * sCR) / denom_cr, 0.0, 1.0))
                mem_pos = (mem_pos + 1) % H

            # --- stagnation accounting ------------------------------------
            if gbest_f < prev_gbest_f:
                stall = 0
            else:
                stall += 1

            if stall >= stall_limit and restarts < max_restarts and evals < search_limit:
                keep = max(1, len(pop) // 4)
                order = np.argsort(fitness)
                pop = pop[order[:keep]].copy()
                fitness = fitness[order[:keep]].copy()
                new_size = max(NP_min, int(round(NP_init * 0.75)))
                new_size = max(keep + 1, new_size)
                n_new = new_size - keep
                n_new = min(n_new, max(0, search_limit - evals))
                if n_new > 0:
                    gens = gbest + restart_sigma * span * rng.randn(n_new, dim)
                    gens = self._reflect(gens)
                    half = n_new // 2
                    if half > 0:
                        gens[:half] = rng.uniform(lb, ub, (half, dim))
                    for k in range(n_new):
                        if evals >= search_limit:
                            break
                        g = gens[k]
                        fg = evaluate_problem(problem, g)
                        evals += 1
                        pop = np.vstack([pop, g.reshape(1, -1)])
                        fitness = np.append(fitness, fg)
                        if fg < gbest_f:
                            gbest_f = float(fg)
                            gbest = g.copy()
                    restart_sigma = max(1e-3, restart_sigma * 0.5)
                    restarts += 1
                stall = 0

            # --- reward: relative gain, once per generation ---------------
            if self.controller is not None and train and hasattr(self.controller, 'store_reward'):
                denom = abs(prev_gbest_f) + abs(gbest_f)
                reward = 0.0 if denom <= 1e-12 else float((prev_gbest_f - gbest_f) / denom)
                reward = float(np.clip(reward, -1.0, 1.0))
                next_obs = {
                    'iteration': iteration,
                    'evals': evals,
                    'gbest_f': gbest_f,
                    'initial_gbest_f': initial_gbest_f,
                    'max_evals': self.max_evals,
                    'pop_frac': len(pop) / float(NP_init),
                    'stall': stall,
                    'stall_limit': stall_limit,
                }
                self.controller.store_reward(reward, next_obs, evals >= search_limit)

        # --- terminal accept-only polish ----------------------------------
        if polish_budget > 0 and evals < max_evals:
            budget = int(min(polish_budget, max_evals - evals))
            if budget > 0:
                xp, fp, used = self._terminal_polish(problem, gbest, gbest_f, budget, rng)
                evals += used
                if np.isfinite(fp) and fp < gbest_f:
                    gbest_f = float(fp)
                    gbest = np.asarray(xp, dtype=float)

        self.stats = {
            'gbest': gbest.tolist(),
            'gbest_f': float(gbest_f),
            'evals': int(evals),
            'iterations': int(iteration),
            'initial_gbest_f': float(initial_gbest_f),
            'initial_population_best': float(np.min(initial_population_fitness)),
            'initial_population_positions': initial_population_positions.tolist(),
            'initial_population_fitness': initial_population_fitness.tolist(),
            'restarts': int(restarts),
        }
        return gbest.tolist(), self.stats
