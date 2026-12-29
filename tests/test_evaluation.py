"""Small protocol checks. No training, benchmark runs, Docker or LLM calls."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from domains.bbob_constrained.dqn_de_util import (
    compute_ri_score, constraint_violation, initial_reference,
)
from domains.evaluation import (
    bbob_budget, check_evaluation, evaluate_run, evaluation_seeds, mean_prediction, prediction_values,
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
        self.assertEqual(training_epochs(['train', 'validate']), 5)
        self.assertEqual(evaluation_seeds('train'), [42])
        self.assertEqual(evaluation_seeds('validate'), list(range(42, 47)))

    def test_bbob_budget_is_independent_of_split(self):
        for dim in (10, 20, 40):
            self.assertEqual(bbob_budget(dim), 500 * dim)
        self.assertEqual(bbob_budget(20, override=100_000), 100_000)
        with self.assertRaises(ValueError):
            bbob_budget(20, override=0)

    def test_failed_run_stays_in_average_without_faking_objectives(self):
        for domain in ('bbob_unconstrained', 'bbob_constrained'):
            with self.subTest(domain=domain):
                inputs = dict(domain=domain, problem_id='p', opt_val=2.0)
                failures = []
                runner = Mock(side_effect=RuntimeError('no result'))
                row = evaluate_run(runner, inputs, controller=None, seed=43,
                                   log_fn=Mock(), failed_runs=failures)
                self.assertEqual(failures[0]['problem_id'], 'p')
                self.assertEqual(failures[0]['seed'], 43)
                self.assertEqual(mean_prediction([row, (0.8, 4, 12, 2)]), '0.4|4.0|12.0|2.0')
                self.assertEqual(mean_prediction([row]), '0.0|||2.0')
                check_evaluation('test', failures, 2)
                with self.assertRaises(RuntimeError):
                    check_evaluation('test', failures, 1)

    def test_zero_scores_and_invalid_runs_are_distinct(self):
        inputs = dict(domain='metabox_mo', problem_id='wfg4')
        failures = []
        runner = Mock(return_value=dict(score=0, hypervolume=0, n_solutions=0))
        kwargs = dict(controller=None, seed=42, log_fn=Mock(), failed_runs=failures)
        self.assertEqual(evaluate_run(runner, inputs, **kwargs), (0, 0, 0))
        check_evaluation('validate', failures, 1)
        self.assertFalse(failures)
        runner.return_value['score'] = float('nan')
        self.assertEqual(evaluate_run(runner, inputs, **kwargs), (0, 0, 0))
        self.assertEqual(len(failures), 1)

    def test_environment_errors_abort_evaluation(self):
        inputs = dict(domain='bbob_unconstrained', problem_id='p')
        failures = []
        for error in (ImportError, FileNotFoundError, MemoryError, SyntaxError):
            with self.subTest(error=error), self.assertRaises(error):
                evaluate_run(Mock(side_effect=error), inputs, controller=None, seed=42,
                             log_fn=Mock(), failed_runs=failures)
        self.assertFalse(failures)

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
