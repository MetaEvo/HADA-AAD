"""Small protocol checks. No training, benchmark runs, Docker or LLM calls."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from domains.bbob_constrained.dqn_de_util import (
    compute_ri_score, constraint_violation, initial_reference,
)
from domains.evaluation import (
    bbob_budget, evaluation_seeds, mean_prediction, prediction_values,
    split_suffix, training_epochs,
)
from domains.metabox_mo.dqn_de_util import run_dqn_de_mo


class ConstrainedScoreTests(unittest.TestCase):
    def setUp(self):
        self.problem = Mock(dimension=1, initial_solution=[-1.0], return_value=12.0)
        self.problem.constraint.side_effect = lambda x: [x[0], -1.0]

    def test_lowest_feasible_objective(self):
        ref = initial_reference(self.problem, np.array([[1], [-1], [-2]]), [1, 8, 6])
        self.assertEqual(ref, 6)
        self.problem.assert_not_called()
        self.assertEqual(compute_ri_score(ref, 4, 2), 0.5)
        self.assertEqual(compute_ri_score(ref, 1, 2, is_feasible=False), 0.0)

    def test_no_feasible_individual(self):
        ref = initial_reference(self.problem, [[1], [2]], [1, 2])
        self.assertEqual(ref, 12)
        self.problem.assert_called_once()
        np.testing.assert_array_equal(self.problem.call_args.args[0], [-1.0])

    def test_sum_of_positive_violations(self):
        self.problem.constraint.side_effect = [[1e-10, -1], [6e-11, 6e-11]]
        self.assertEqual(initial_reference(self.problem, [[0], [0]], [8, 5]), 8)

    def test_invalid_constraints_fail(self):
        for invalid in ([], None, [np.nan], [np.inf], ValueError()):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.problem.constraint.side_effect = [invalid]
                constraint_violation(self.problem, [1.0])


class EvaluationTests(unittest.TestCase):
    def test_formal_and_proxy_defaults(self):
        self.assertEqual(training_epochs(['test']), 10)
        self.assertEqual(evaluation_seeds('test'), list(range(42, 52)))
        self.assertEqual(bbob_budget(20, final=True), 100_000)
        self.assertEqual(training_epochs(['train', 'validate']), 5)
        self.assertEqual(evaluation_seeds('train'), [42])
        self.assertEqual(evaluation_seeds('validate'), list(range(42, 47)))
        self.assertEqual(bbob_budget(20, final=False), 10_000)

    def test_split_overrides(self):
        self.assertEqual(evaluation_seeds('test', [3], {'test': [5, 9]}), [5, 9])
        self.assertEqual(evaluation_seeds('train', [6]), [42])
        self.assertEqual([split_suffix(s) for s in ('test', 'train', 'validate')],
                         ['', '_train', '_validate'])

    def test_wfg_initialization(self):
        problem = SimpleNamespace(dim=2, func=Mock())
        for stats in ({}, {'archive_positions': []}, {'archive_positions': None}):
            with self.subTest(stats=stats):
                module = Mock()
                module.DEOptimizer.return_value.optimize.return_value = (None, stats)
                result = run_dqn_de_mo(problem, module, None, mode='test')
                values = prediction_values('metabox_mo', result)
                self.assertEqual(values, (0, 0, 0))
                self.assertEqual(len(mean_prediction([values] * 5).split('|')), 3)
        problem.func.assert_not_called()

    def test_invalid_archive_is_an_error(self):
        problem = SimpleNamespace(dim=2, func=Mock(return_value=[[0.1, 0.2]]))
        module = Mock()
        module.DEOptimizer.return_value.optimize.return_value = (
            None, {'archive_positions': [[0.0, 1.0]]}
        )
        with self.assertRaises(ValueError):
            run_dqn_de_mo(problem, module, None, mode='test')

    def test_all_prediction_fields_are_averaged(self):
        rows = [(0.123451, 4, 7, 1), (0.123453, 6, 9, 1)]
        result = [float(x) for x in mean_prediction(rows).split('|')]
        np.testing.assert_allclose(result, [0.123452, 5, 8, 1], atol=1e-14)


if __name__ == '__main__':
    unittest.main()
