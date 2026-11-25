"""Small serial MOM6 grid and preservation checks; no production data."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import netCDF4
import numpy as np
import xarray as xr
import yaml

from gents.dimensions import LEVEL_DIMENSIONS
from gents.real_info_processor import RealInfoProcessor, QUALITY_DECISIONS, real_info
from gents.spatial_quality import (MOM6DSSIMScorer, dssim_score,
                                   normalize_mom6_grid)


class OceanDataset:
    def __init__(self, level='rho2_l', shape=(1, 2, 16, 20), horizontal=('yh', 'xh')):
        self.dims = ('time', level, *horizontal)
        self.data = np.random.default_rng(19).normal(size=shape).astype('float32')
        self.coords = {dim: np.arange(size, dtype='float64') for dim, size in zip(self.dims, shape)}

    def get_var_dtype(self, variable):
        return self.data.dtype if variable == 'thetao' else self.coords[variable].dtype

    def get_var_data_shape(self, variable):
        return list(self.data.shape if variable == 'thetao' else self.coords[variable].shape)

    def get_var_dimensions(self, variable):
        return list(self.dims) if variable == 'thetao' else [variable]

    def get_var_attrs(self, variable):
        if variable == 'time':
            return {'units': 'days since 0001-01-01', 'calendar': 'noleap'}
        return {'units': 'K'} if variable == 'thetao' else {}

    def get_global_attrs(self):
        return {'title': 'small synthetic MOM6 fixture'}

    def get_var_vals(self, variable, time_index_start=None, time_index_end=None):
        if variable != 'thetao':
            return self.coords[variable]
        return self.data if time_index_start is None else self.data[time_index_start:time_index_end]


class MOM6QualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def processor(self, *, default_ordering=False, **changes):
        options = dict(use_real_info=True, cap_policy='dssim_backoff',
                       default_real_info=.99, real_info_eval_freq=1,
                       fixed_point=False, use_natural_ordering=False,
                       dssim_unscorable='preserve')
        options.update(changes)
        if default_ordering:
            options.pop('use_natural_ordering')
        path = self.root / 'real_info.yaml'
        path.write_text(yaml.safe_dump(options))
        return RealInfoProcessor(path)

    def test_normalization_preserves_native_bits_and_staggering(self):
        values = np.arange(24, dtype='float32').reshape(2, 3, 4)
        values[0, 0, 0] = -0.
        values[1, 1, 1] = np.nan
        field = xr.DataArray(values, dims=('rho2_l', 'yq', 'xh'))
        result = normalize_mom6_grid(field)
        self.assertEqual(result.dims, ('rho2_l', 'lat', 'lon'))
        np.testing.assert_array_equal(result.values.view('uint32'), values.view('uint32'))

    def test_online_score_matches_saved_cf_decoding(self):
        values = np.random.default_rng(23).normal(size=(2, 16, 20)).astype('float32')
        values[:, :2, :3] = -999.
        values[1, 3:, 3:] += .01
        attrs = {'_FillValue': np.float32(-999.), 'scale_factor': .5, 'add_offset': 2.}
        scorer = MOM6DSSIMScorer(('yq', 'xh'), (16, 20))
        online = scorer.score(values[0].ravel(), values[1].ravel(), attrs)
        path = self.root / 'scaled.nc'
        xr.DataArray(values, dims=('collection', 'yq', 'xh'), attrs=attrs).to_dataset(name='thetao').to_netcdf(path)
        with xr.open_dataset(path) as ds:
            pair = normalize_mom6_grid(ds.thetao.load())
        offline = dssim_score(pair.isel(collection=0), pair.isel(collection=1))
        self.assertTrue(np.isfinite(online))
        self.assertAlmostEqual(online, offline, places=12)

    def test_every_vertical_name_has_per_level_baseline_counts(self):
        for level in LEVEL_DIMENSIONS:
            with self.subTest(level=level):
                ds = OceanDataset(level)
                output, bits = self.processor(use_real_info=False, cap_policy='hard').shave_data(
                    ds.data, ds, 'thetao', list(ds.dims), [0, 0], 0)
                np.testing.assert_array_equal(output, ds.data)
                self.assertEqual(bits.tolist(), [0, 0])

    def test_thin_section_is_preserved_without_native_selection(self):
        ds = OceanDataset('z_l', (1, 2, 16, 1), ('yh_sub01', 'xh_sub01'))
        processor = self.processor()
        with patch.object(real_info, 'pick_bits_to_shave_binary_search') as select:
            output, bits = processor.shave_data(ds.data, ds, 'thetao', list(ds.dims), [0, 0], 0)
        select.assert_not_called()
        np.testing.assert_array_equal(output.view('uint32'), ds.data.view('uint32'))
        self.assertEqual(bits.tolist(), [0, 0])
        self.assertEqual(processor.last_quality['ri_recommended_bits'].tolist(), [-1, -1])
        self.assertEqual(processor.last_quality['shave_decision'].tolist(),
                         [QUALITY_DECISIONS['unscorable_preserved']] * 2)
        self.assertTrue(np.isnan(processor.last_quality['dssim_final']).all())

    def test_unscorable_grids_preserve_with_default_ordering_across_snapshots(self):
        grids = [
            ((1, 2, 16, 1), ('yh_sub01', 'xh_sub01')),
            ((1, 2, 1), ('scalar_axis',)),
        ]
        for policy in ('dssim_override', 'dssim_backoff'):
            for shape, horizontal in grids:
                with self.subTest(policy=policy, horizontal=horizontal):
                    ds = OceanDataset('z_l', shape, horizontal)
                    ds.data.flat[0] = -0.0
                    ds.data.flat[1] = np.nan
                    processor = self.processor(
                        default_ordering=True, cap_policy=policy,
                        max_shave_bits=4, real_info_eval_freq=2)
                    self.assertTrue(processor.use_natural_ordering)
                    with patch.object(real_info, 'pick_bits_to_shave_binary_search') as select, \
                            patch.object(real_info, 'shave') as shave, \
                            patch.object(processor, 'get_natural_ordering') as ordering:
                        bits = [0, 0]
                        for timestep in range(3):
                            output, bits = processor.shave_data(
                                ds.data, ds, 'thetao', list(ds.dims), bits, timestep)
                            np.testing.assert_array_equal(output.view('uint32'), ds.data.view('uint32'))
                            np.testing.assert_array_equal(bits, [0, 0])
                            np.testing.assert_array_equal(processor.last_quality['ri_recommended_bits'], [-1, -1])
                            np.testing.assert_array_equal(
                                processor.last_quality['shave_decision'],
                                [QUALITY_DECISIONS['unscorable_preserved']] * 2)
                            self.assertTrue(np.isnan(processor.last_quality['dssim_candidate']).all())
                            if policy == 'dssim_backoff':
                                self.assertTrue(np.isnan(processor.last_quality['dssim_final']).all())
                                np.testing.assert_array_equal(processor.last_quality['dssim_evaluations'], [0, 0])
                    select.assert_not_called()
                    shave.assert_not_called()
                    ordering.assert_not_called()

    def test_mom6_error_policy_and_scorable_ordering_are_unchanged(self):
        thin = OceanDataset('z_l', (1, 2, 16, 1), ('yh_sub01', 'xh_sub01'))
        processor = self.processor(default_ordering=True, dssim_unscorable='error')
        with self.assertRaisesRegex(ValueError, 'more than ten cells'):
            processor.shave_data(thin.data, thin, 'thetao', list(thin.dims), [0, 0], 0)

        grid = OceanDataset()
        processor = self.processor(default_ordering=True)
        with self.assertRaisesRegex(ValueError, 'use_natural_ordering: false'):
            processor.shave_data(grid.data, grid, 'thetao', list(grid.dims), [0, 0], 0)

    def test_unscorable_reference_preserves_original_including_nan_bits(self):
        processor = self.processor()
        original = np.array([1., np.nan, -0.], dtype='float32')
        scorer = Mock()
        scorer.score.return_value = float('nan')
        processor._timing_phases = {name: {'seconds': 0., 'calls': 0, 'failed_calls': 0}
                                    for name in ('shave', 'dssim_score')}
        count, output, _, score, _, decision = processor._dssim_backoff(
            original, original.copy(), 8, scorer, {})
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(output.view('uint32'), original.view('uint32'))
        self.assertTrue(np.isnan(score))
        self.assertEqual(decision, 'unscorable_preserved')

    def test_writer_saves_matching_depth_diagnostics(self):
        from gents.timeseries import write_timeseries_file

        for level in ('z_l', 'z_i', 'rho2_l', 'rho2_i'):
            with self.subTest(level=level):
                ds = OceanDataset(level)
                processor = self.processor()
                path = self.root / f'{level}.nc'
                with patch.object(real_info, 'pick_bits_to_shave_binary_search',
                                  side_effect=lambda values, *args, **kwargs: (0, values.copy())):
                    write_timeseries_file(ds, str(path), 'thetao', ds.coords,
                                          real_info_processor=processor)
                with netCDF4.Dataset(path) as output:
                    self.assertEqual(output['bits_shaved'].shape, (1, 2))
                    self.assertEqual(output['dssim_final'].shape, (1, 2))
                    np.testing.assert_array_equal(output['thetao'][:], ds.data)
                    np.testing.assert_allclose(output['dssim_final'][:], 1.)

    def test_analysis_adapter_keeps_streams_levels_and_bit_counts(self):
        from gents.mom6_analysis import configure_stats

        script = Path(__file__).resolve().parents[3] / 'benchmarking/analysis_scripts/compute_ldcpy_stats.py'
        stats = configure_stats(script)
        paths = []
        for name in ('reference', 'candidate'):
            path = self.root / f'{name}.mom6.h.rho2.thetao.003001-003012.nc'
            ds = OceanDataset()
            xr.Dataset({'thetao': (ds.dims, ds.data),
                        'bits_shaved': (('bits_shaved_time', 'levels'), [[0, 0]])},
                       coords=ds.coords).to_netcdf(path)
            paths.append(str(path))
        self.assertEqual(stats.parse_cesm_filename(paths[0]), ('rho2', 'thetao', '003001-003012'))
        result = stats.build_collection_data_array_unweighted('thetao', paths, ['reference', 'candidate'])
        self.assertEqual(result.dims, ('collection', 'rho2_l', 'lat', 'lon'))
        self.assertEqual(result.bits_shaved.shape, (2, 2))
        self.assertEqual(stats.get_level_dimension(result), 'rho2_l')

    def test_distinct_section_streams_are_not_merged_by_matching_tile_bounds(self):
        from gents.hfcollection import merge_fragmented_groups

        groups, metadata = {}, {}
        for stream in ('Florida_Bahamas', 'Florida_Bahamas_extended'):
            for month in ('01', '02'):
                prefix = f'/tmp/case.mom6.h.{stream}.0030-{month}'
                path = Path(prefix + '.nc.0655')
                groups[prefix + '*'] = [path]
                metadata[path] = Mock()
                metadata[path].get_dim_bounds.return_value = {'xh': [1], 'yh': [2, 3]}
        merged = merge_fragmented_groups(groups, metadata)
        self.assertEqual(len(merged), 2)
        for paths in merged.values():
            self.assertEqual(len(paths), 2)
            self.assertEqual(len({path.name.split('.mom6.h.')[1].split('.')[0] for path in paths}), 1)


if __name__ == '__main__':
    unittest.main()
