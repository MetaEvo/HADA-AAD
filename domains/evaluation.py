"""Shared settings and prediction formats for search and final evaluation."""
from math import isfinite
from statistics import fmean


def training_epochs(splits, requested=None):
    epochs = requested if requested is not None else (10 if 'test' in splits else 5)
    if epochs < 1:
        raise ValueError("num_epochs must be positive")
    return epochs


def evaluation_seeds(split, seeds=None, by_split=None):
    override = (by_split or {}).get(split)
    if override:
        return list(override)
    if split == 'train':
        return [42]
    if seeds:
        return list(seeds)
    return list(range(42, 52 if split == 'test' else 47))


def split_suffix(split):
    return {'test': '', 'validate': '_validate', 'train': '_train'}[split]


def bbob_budget(dimension, *, override=None):
    """Use the same per-problem budget for training and all requested splits."""
    if override is None:
        return max(1000, 500 * dimension)
    if override < 1:
        raise ValueError("The BBOB evaluation budget must be positive")
    return override


_FIELDS = {
    'bbob_unconstrained': ('score', 'gbest_f', 'initial_gbest_f', 'opt_val'),
    'bbob_constrained': ('score', 'gbest_f', 'initial_best', 'opt_val'),
    'metabox_mo': ('score', 'hypervolume', 'n_solutions'),
}


def prediction_values(domain, result):
    values = tuple(float(result[field]) for field in _FIELDS[domain])
    if not all(map(isfinite, values)):
        raise ValueError(f"Non-finite prediction for {domain}: {values}")
    return values


def evaluate_run(runner, inputs, *, controller, seed, log_fn, failed_runs):
    """Score one fixed-policy run. Keep a failed run in the score denominator."""
    domain = inputs['domain']
    problem = inputs['problem_id']
    try:
        result = runner(inputs, log_fn=log_fn, mode='test', controller=controller, seed=seed)
        return prediction_values(domain, result)
    except (ImportError, SyntaxError, NameError, OSError, MemoryError, RecursionError):
        # An unusable program or environment invalidates the evaluation.
        raise
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        failed_runs.append({'problem_id': problem, 'seed': seed, 'error': error})
        log_fn(f"Failed run on {problem}, seed {seed}, score=0: {error}")
        if domain == 'metabox_mo':
            return (0.0, 0.0, 0.0)
        # There is no observed objective value for a failed BBOB run.
        return (0.0, None, None, inputs.get('opt_val'))


def check_evaluation(split, failed_runs, total):
    """A broken evaluation is distinct from valid runs that all scored zero."""
    if total and len(failed_runs) == total:
        raise RuntimeError(f"All {total} runs failed on {split}: {failed_runs[0]['error']}")


def mean_prediction(rows):
    """Average every score, and only the observed values of each diagnostic."""
    fields = []
    for column in zip(*rows, strict=True):
        observed = [v for v in column if v is not None]
        fields.append(str(fmean(observed)) if observed else '')
    return '|'.join(fields)
