"""Serial regressions for MOM6 section tiles; only tiny temporary files."""

from pathlib import Path
from concurrent.futures import Future
from datetime import timedelta
import tempfile
import unittest
from unittest.mock import patch

import netCDF4
import numpy as np

from gents.hfcollection import HFCollection, merge_fragmented_groups
from gents.meta import get_meta_from_path
from gents.mhfdataset import MHFDataset
from gents.real_info_processor import RealInfoProcessor
from gents.timeseries import TSCollection, generate_time_series


class MOM6FragmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_tiles(self, x_values=None, fields_by_tile=None):
        if x_values is None:
            x_values = (np.arange(11), np.arange(11, 29), np.arange(29, 39))
        paths, groups = [], {}
        for month in (1, 2):
            monthly = []
            for tile, values in enumerate(x_values):
                path = self.root / f'case.mom6.h.Barents_Opening.0030-{month:02d}.nc.{884 + tile:04d}'
                alias = 'xh_sub03' if tile == 0 else 'xh_sub02'
                with netCDF4.Dataset(path, 'w') as ds:
                    for dim, size in (('time', None), ('z_l', 34), ('z_i', 35),
                                      ('yh_sub01', 1), ('yq_sub01', 1),
                                      ('xh_sub01', len(values)), (alias, len(values))):
                        ds.createDimension(dim, size)
                        coordinate = ds.createVariable(dim, 'f8', (dim,))
                        if dim == 'time':
                            coordinate[:] = [month * 30.]
                            coordinate.units = 'days since 0001-01-01'
                            coordinate.calendar = 'noleap'
                        elif dim in ('xh_sub01', alias):
                            coordinate[:] = values
                            coordinate.domain_decomposition = [0, 38, int(min(values)), int(max(values))]
                        else:
                            coordinate[:] = np.arange(size)
                    field = month * 1000. + np.arange(34)[:, None] * 100. + values[None, :]
                    for name, horizontal in (('volcello', ('yh_sub01', 'xh_sub01')),
                                             ('vmo', ('yq_sub01', alias))):
                        if fields_by_tile is not None and name not in fields_by_tile[tile]:
                            continue
                        variable = ds.createVariable(name, 'f4', ('time', 'z_l', *horizontal))
                        variable[:] = field[None, :, None, :]
                paths.append(path)
                monthly.append(path)
            # Filesystem discovery order need not select the same first tile.
            groups[str(self.root / f'case.mom6.h.Barents_Opening.0030-{month:02d}*')] = (
                monthly if month == 1 else monthly[::-1])
        return paths, groups

    def collection(self, paths, groups):
        metadata = {path: get_meta_from_path(path) for path in paths}
        history = HFCollection(str(self.root), meta_map=metadata,
                               hf_groups=merge_fragmented_groups(groups, metadata),
                               step_map={path: timedelta(days=30) for path in paths})
        return TSCollection(history, str(self.root / 'output'))

    @staticmethod
    def expected(x_values):
        return np.stack([month * 1000. + np.arange(34)[:, None] * 100. + x_values[None, :]
                         for month in (1, 2)])[:, :, None, :].astype('float32')

    def test_all_months_and_tile_aliases_form_one_complete_section(self):
        _, groups = self.write_tiles()
        merged = merge_fragmented_groups(groups, {})
        self.assertEqual(len(merged), 1)
        paths = next(iter(merged.values()))
        self.assertEqual(len(paths), 6)
        with MHFDataset(paths) as source:
            self.assertEqual(source.get_var_dimensions('vmo'), ['time', 'z_l', 'yq_sub01', 'xh_sub03'])
            self.assertEqual(source.get_var_data_shape('vmo'), [2, 34, 1, 39])
            np.testing.assert_array_equal(source.get_var_vals('xh_sub03'), np.arange(39))
            for variable in ('volcello', 'vmo'):
                np.testing.assert_array_equal(source.get_var_vals(variable), self.expected(np.arange(39)))
                np.testing.assert_array_equal(source.get_var_vals(variable, 1, 2), self.expected(np.arange(39))[1:])

    def test_coordinate_scatter_preserves_descending_and_interleaved_tiles(self):
        paths, _ = self.write_tiles((np.array([2, 0]), np.array([3, 1])))
        with MHFDataset(paths) as source:
            np.testing.assert_array_equal(source.get_var_vals('vmo'), self.expected(np.arange(4)))

    def test_both_baselines_write_complete_multimonth_sections(self):
        paths, _ = self.write_tiles()
        config = self.root / 'baseline.yaml'
        config.write_text('use_real_info: false\nfixed_point: false\nuse_natural_ordering: false\n')
        secondary = ['xh_sub01', 'yh_sub01', 'z_l', 'z_i', 'time', 'xh_sub03', 'yq_sub01']
        for mode in ('uncompressed', 'compressed_only'):
            compression = {} if mode == 'uncompressed' else {'compression': 'zlib', 'complevel': 5}
            (self.root / mode).mkdir()
            output = generate_time_series(
                paths, str(self.root / mode / 'case.mom6.h.Barents_Opening'), secondary,
                {name: {'ts_string': '003001-003002', **compression} for name in ('volcello', 'vmo')},
                RealInfoProcessor(config))
            self.assertEqual(len(output), 2)
            for path, name in zip(output, ('volcello', 'vmo')):
                with netCDF4.Dataset(path) as ds:
                    np.testing.assert_array_equal(ds[name][:], self.expected(np.arange(39)))
                    self.assertEqual(ds['bits_shaved'].shape, (2, 34))
                    np.testing.assert_array_equal(ds['bits_shaved'][:], 0)
                    self.assertEqual(bool(ds[name].filters()['zlib']), mode == 'compressed_only')

    def test_conflicting_global_decomposition_is_rejected(self):
        paths, _ = self.write_tiles()
        with netCDF4.Dataset(paths[1], 'a') as ds:
            ds['xh_sub02'].domain_decomposition = [20, 58, 31, 48]
        with MHFDataset(paths) as source, self.assertRaisesRegex(ValueError, 'global tile bounds'):
            source.get_var_data_shape('vmo')

    def test_disjoint_tracer_and_transport_tiles_both_get_orders(self):
        paths, groups = self.write_tiles(fields_by_tile=(('vmo',), ('vmo',), ('volcello',)))
        orders = {order['primary_var']: order for order in self.collection(paths, groups)}
        self.assertEqual(set(orders), {'vmo', 'volcello'})
        self.assertEqual(len(orders['vmo']['hf_paths']), 4)
        self.assertEqual(len(orders['volcello']['hf_paths']), 2)
        for variable, order in orders.items():
            for path in order['hf_paths']:
                with netCDF4.Dataset(path) as ds:
                    self.assertIn(variable, ds.variables)
            with MHFDataset(order['hf_paths']) as source:
                source.get_var_vals(variable)

    def test_batching_does_not_merge_different_tile_sets_sharing_first_tile(self):
        paths, groups = self.write_tiles(fields_by_tile=(('vmo', 'volcello'), ('vmo',), ('volcello',)))
        collection = self.collection(paths, groups)
        submitted = []

        class InlineExecutor:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def submit(self, function, **kwargs):
                submitted.append(kwargs)
                result = Future()
                result.set_result({'paths': [], 'timings': []})
                return result

        with patch('gents.timeseries.ProcessPoolExecutor', InlineExecutor):
            collection.execute(optimize=True, optimize_batch_n=200, raise_errors=True)
        self.assertEqual(len(submitted), 2)
        self.assertEqual({tuple(item['ts_args']) for item in submitted}, {('vmo',), ('volcello',)})
        self.assertNotEqual(submitted[0]['hf_paths'], submitted[1]['hf_paths'])


if __name__ == '__main__':
    unittest.main()
