"""Small serial checks for independently measured shaving phases."""

from contextlib import ExitStack
import unittest
from unittest.mock import Mock, mock_open, patch

import numpy as np
import yaml

from gents import real_info_processor as processor_module


class RealInfoTimingTests(unittest.TestCase):
    def setUp(self):
        self.clock = 0.0
        self.recommendation = 8
        self.data = np.arange(1, 17, dtype=np.float32).reshape(1, 2, 8)
        self.dataset = Mock()
        self.dataset.get_var_dtype.return_value = self.data.dtype
        self.dataset.get_var_attrs.return_value = {}
        options = dict(use_real_info=True, default_real_info=.99,
                       real_info_eval_freq=2, use_natural_ordering=False,
                       max_shave_bits=4, cap_policy='dssim_override')
        with patch('builtins.open', mock_open(read_data=yaml.safe_dump(options))):
            self.processor = processor_module.RealInfoProcessor('timing.yaml')

        self.scorer = Mock()
        self.scorer.metadata.return_value = {'method': 'linear'}
        self.scorer.score.side_effect = self.score
        self.processor._quality_scorer = self.scorer
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(processor_module, 'perf_counter', lambda: self.clock))
        stack.enter_context(patch.object(self.processor, '_prepare_dssim', side_effect=self.prepare))
        self.search = stack.enter_context(patch.object(
            processor_module.real_info, 'pick_bits_to_shave_binary_search', side_effect=self.select))
        self.direct = stack.enter_context(patch.object(
            processor_module.real_info, 'shave', side_effect=self.shave))

    def prepare(self, *args):
        self.clock += 7.0
        return self.scorer

    def select(self, data, *args, **kwargs):
        self.clock += 2.0
        return self.recommendation, data.copy()

    def shave(self, data, *args):
        self.clock += 5.0
        return data.copy()

    def score(self, *args, **kwargs):
        self.clock += 3.0
        return .99  # Exercise the separately timed fallback shave.

    def call(self, timestep=0, variable='U'):
        return self.processor.shave_data(
            self.data, self.dataset, variable, ['time', 'lev', 'ncol'], [4, 4], timestep)

    def test_selection_cached_scoring_and_fallback_times_are_separate(self):
        output, counts = self.call()
        np.testing.assert_array_equal(output, self.data)
        self.assertEqual(counts.tolist(), [4, 4])
        self.call(timestep=1)
        summary = self.processor.timing_summary('U')
        expected = {'bit_selection': (2, 4.), 'dssim_prepare': (2, 14.),
                    'dssim_score': (4, 12.), 'shave': (6, 30.)}
        for name, (calls, seconds) in expected.items():
            self.assertEqual(summary['phases'][name],
                             {'calls': calls, 'seconds': seconds, 'failed_calls': 0})
        self.assertEqual(summary['seconds'], 60.)
        self.assertEqual(summary['modes']['selection']['calls'], 1)
        self.assertEqual(summary['modes']['cached']['calls'], 1)
        self.assertEqual(self.processor.last_timing['phases']['bit_selection']['calls'], 0)
        self.assertEqual(self.search.call_count, 2)  # One selection per level, not per timestep.
        self.assertEqual(self.scorer.score.call_count, 4)

    def test_within_cap_skips_scoring(self):
        self.recommendation = 3
        self.call()
        phases = self.processor.timing_summary('U')['phases']
        self.assertEqual(phases['bit_selection']['seconds'], 4.)
        self.assertEqual(phases['dssim_prepare']['seconds'], 7.)
        self.assertEqual(phases['dssim_score']['calls'], 0)
        self.assertEqual(phases['shave']['calls'], 0)
        self.scorer.score.assert_not_called()

    def test_backoff_pairs_cached_counts_with_spatially_ordered_data(self):
        self.processor.cap_policy = 'dssim_backoff'
        self.processor.use_natural_ordering = True
        coordinates = {'lon': np.arange(8)[::-1], 'lat': np.arange(8)}
        self.dataset.get_var_vals.side_effect = lambda name: coordinates[name]
        self.search.side_effect = lambda data, *args, **kwargs: (8, data + 8)
        self.direct.side_effect = lambda data, length, count, config: data + count

        def score(source, candidate, attrs=None):
            return 1.0 if np.max(candidate - source) <= 3 else .99

        self.scorer.score.side_effect = score
        output, counts = self.call()
        np.testing.assert_array_equal(counts, [3, 3])
        np.testing.assert_array_equal(output, self.data + 3)
        np.testing.assert_array_equal(self.processor.last_quality['ri_recommended_bits'], [8, 8])
        np.testing.assert_array_equal(
            self.processor.last_quality['shave_decision'],
            [processor_module.QUALITY_DECISIONS['backoff_accepted']] * 2)
        np.testing.assert_array_equal(self.processor.last_quality['dssim_evaluations'], [5, 5])
        for call in self.scorer.score.call_args_list:
            source = call.args[0]
            self.assertTrue(any(np.array_equal(source, self.data[0, level]) for level in range(2)))

        self.scorer.score.reset_mock()
        output, counts = self.processor.shave_data(
            self.data, self.dataset, 'U', ['time', 'lev', 'ncol'], counts, 1)
        np.testing.assert_array_equal(counts, [3, 3])
        np.testing.assert_array_equal(output, self.data + 3)
        np.testing.assert_array_equal(self.processor.last_quality['ri_recommended_bits'], [8, 8])
        np.testing.assert_array_equal(
            self.processor.last_quality['shave_decision'],
            [processor_module.QUALITY_DECISIONS['cached']] * 2)
        self.scorer.score.assert_not_called()

    def test_fixed_and_bypassed_calls_do_not_count_selection_or_dssim(self):
        self.processor.cap_policy = 'hard'
        self.processor.n_bits_to_shave_default = 3
        self.call()
        phases = self.processor.timing_summary('U')['phases']
        self.assertEqual(phases['shave']['seconds'], 10.)
        for name in ('bit_selection', 'dssim_prepare', 'dssim_score'):
            self.assertEqual(phases[name]['calls'], 0)
        self.processor.real_info_flag = False
        self.call(variable='V')
        bypass = self.processor.timing_summary('V')
        self.assertEqual(bypass['seconds'], 0.)
        self.assertTrue(all(phase['calls'] == 0 for phase in bypass['phases'].values()))
        self.search.assert_not_called()
        self.scorer.score.assert_not_called()

    def test_failed_scoring_keeps_elapsed_time_and_propagates_error(self):
        def fail(*args, **kwargs):
            self.clock += 3.
            raise RuntimeError('score failed')

        self.scorer.score.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, 'score failed'):
            self.call()
        summary = self.processor.timing_summary('U')
        self.assertEqual(summary['seconds'], 12.)
        self.assertEqual(summary['phases']['dssim_score'],
                         {'calls': 1, 'seconds': 3., 'failed_calls': 1})
        self.assertEqual(summary['phases']['bit_selection']['seconds'], 2.)
        self.assertTrue(self.processor.last_timing['failed'])
        self.assertEqual(summary['modes']['selection']['failed_calls'], 1)
        self.direct.assert_not_called()

    def test_summaries_are_isolated_and_reset_between_output_files(self):
        self.call()
        summary = self.processor.timing_summary('U')
        summary['phases']['bit_selection']['seconds'] = -1.
        self.assertEqual(self.processor.timing_summary('U')['phases']['bit_selection']['seconds'], 4.)
        self.call(variable='V')
        self.assertEqual(self.processor.timing_summary('V')['phases']['bit_selection']['seconds'], 4.)
        self.processor.reset_output_state()
        self.assertEqual(self.processor.timing_summary('U'), {})
        self.assertIsNone(self.processor.last_timing)
        self.call(timestep=1)
        self.assertEqual(self.processor.timing_summary('U')['phases']['bit_selection']['seconds'], 4.)


if __name__ == '__main__':
    unittest.main()
