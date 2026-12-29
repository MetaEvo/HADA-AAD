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


def bbob_budget(dimension, final):
    if final and dimension == 20:
        return 100_000
    return max(1000, 500 * dimension)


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


def mean_prediction(rows):
    """Average the per-run scores and diagnostics without rounding the scores."""
    columns = zip(*rows, strict=True)
    return '|'.join(str(fmean(column)) for column in columns)
