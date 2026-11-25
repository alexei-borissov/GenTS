##!/usr/bin/env python
#"""
#real_info_processor.py
#
#Handles real information compression and bit shaving for floating-point data.
#"""
#import numpy as np
#import sys
#import yaml
#from pathlib import Path
#from typing import Any, Optional
#
## Add path to access the real_info module from real-information package
#sys.path.insert(1, str(Path(__file__).parent.parent.parent / 'install' / 'real-information'))
#import real_info
#
#def prod(iterable):
#    """
#    Compute the product of elements in an iterable.
#    
#    :param iterable: An iterable of numbers
#    :return: The product of the numbers
#    """
#    result = 1
#    for x in iterable:
#        result *= x
#    return result
#
#
#class RealInfoProcessor:
#    """
#    Processor for real information-based data compression.
#    
#    This class handles the shaving of least significant bits from floating-point
#    data while preserving real information based on a specified tolerance.
#    """
#    
#    def __init__(self, config_path: Optional[str] = None, n_bits_to_shave: Optional[int] = -1):
#        """
#        Initialize the RealInfoProcessor.
#        
#        :param config_path: Path to YAML configuration file containing real info settings
#        """
#        if config_path is not None:
#            # Load configuration from YAML file
#            with open(config_path, 'r') as f:
#                config = yaml.safe_load(f)
#            
#            self.real_info_flag = config.get('use_real_info', False)
#            self.real_info_tol = config.get('default_real_info', 0.99)
#            self.real_info_per_variable = {}
#            variables = config.get("variables", [])
#            if isinstance(variables, list):
#                for var in variables:
#                    var_name = var.get("var_name")
#                    var_tol = var.get("real_info", self.real_info_tol)
#                    self.real_info_per_variable[var_name] = var_tol
#            self.real_info_eval_freq = config.get('real_info_eval_freq', 1)
#            self.use_natural_ordering = config.get('use_natural_ordering', True)
#            self.n_bits_to_shave_default = n_bits_to_shave
#            self.bits_to_shave = []
#            self.natural_order = []
#            self.permute_order = []
#            # remember config path for passing to underlying real-info C library
#            self.real_info_config_path = config_path
#
#        else:
#            # Use provided parameters (backward compatibility)
#            self.real_info_flag = False
#            self.real_info_tol =  0.99
#            self.real_info_per_variable = {}
#            self.real_info_eval_freq = 1
#            self.use_natural_ordering = True
#            self.n_bits_to_shave_default = n_bits_to_shave
#            self.bits_to_shave = []
#            self.natural_order = []
#            self.permute_order = []
#            self.real_info_config_path = None
#    
#    @staticmethod
#    def is_float_type(x: Any) -> bool:
#        """
#        Check if a type or dtype is a floating-point type.
#        
#        :param x: Type or dtype to check
#        :return: True if x is a floating-point type, False otherwise
#        """
#        if x is float:
#            return True
#        elif x == "float32":
#            return True
#        elif x == "float64":
#            return True
#        try:
#            return issubclass(x, np.floating)
#        except TypeError:
#            return False
#
#    def get_natural_ordering(self, input_data: np.ndarray, dataset, dims: np.ndarray):# -> np.ndarray:
#        """
#        Reorder the input data to longitude-major order. 
#        
#        :param dataset: Input data array
#        :return: indices that would sort the data in longitude-major order
#        """
#
#        if 'lon' in dims and 'lat' in dims:
#            n_lon = input_data.shape[dims.index('lon')]
#            n_lat = input_data.shape[dims.index('lat')]
#            self.natural_order = range(n_lon * n_lat)
#            self.permute_order = range(n_lon * n_lat)
#        elif 'lon' not in dims and 'lat' not in dims:
#            lon = dataset.get_var_vals("lon")
#            lat = dataset.get_var_vals("lat")
#            lon_lat = zip(lon, lat)
#            self.natural_order = sorted(range(len(lon)), key=lambda i: (lon[i], lat[i]))
#            self.permute_order = [None] * len(self.natural_order)
#            for natural_index, original_index in enumerate(self.natural_order):
#                self.permute_order[original_index] = natural_index
#        else:
#            raise ValueError("Invalid dimensions: either both 'lon' and 'lat' must be present, or neither should be.")
#
#    
#    def shave_data(self, input_data: np.ndarray, input_dataset, variable: str, dims: np.ndarray, bits_shaved: np.ndarray, timestep: int, time_chunk_size = 1, n_bits_to_shave = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
#        """
#        Apply real information-based bit shaving to input data.
#        
#        Shaves least significant bits from floating-point data while preserving
#        information content based on the configured tolerance.
#        
#        :param input_data: Input data array to be shaved
#        :param input_dataset: Dataset object containing metadata (must have get_var_dtype method)
#        :param variable: Name of the variable being processed
#        :param dims: Dimensions of the input data
#        :param timestep: Current timestep
#        :return: Shaved data, per-level bits shaved, and per-level real
#            information for each bit position.
#        """
#
#        # If we're going to be shaving data it must be on a per-snapshot basis. 
#        # Note: if parameter isn't passed, it is assumed a time-independent variable is passed in, hence no need to check.
#        assert(time_chunk_size == 1) 
#
#        input_dtype = np.dtype(input_dataset.get_var_dtype(variable))
#        is_floating = np.issubdtype(input_dtype, np.floating)
#
#        level_index = -1
#        possible_level_names = ["lev", "zl", "zi"]
#        for level_name in possible_level_names:
#            if level_name in dims:
#                if level_index != -1:
#                    raise ValueError("Multiple level dimensions found.")
#                else:
#                    level_index = dims.index(level_name)
#
#        result = np.zeros(np.shape(input_data), dtype=input_dtype)
#
#        if self.use_natural_ordering and (len(self.natural_order) == 0):
#            self.get_natural_ordering(input_data, input_dataset, dims)
#        
#        n_levels = 1 # Default to 1 if no level dimension is present
#        if level_index != -1:
#            n_levels = input_data.shape[level_index]
#        n_info_bits = input_dtype.itemsize * 8 if is_floating else 1
#        real_info_per_bit = np.zeros((n_levels, n_info_bits), dtype=np.float64)
#
#        if self.real_info_flag and is_floating:
#            self.bits_to_shave = bits_shaved
#
#            for i in range(n_levels):
#                reshape_dims = input_data.shape
#                idx = []
#                if level_index == -1:
#                    flat_array = np.asarray(input_data).flatten()
#                    if self.use_natural_ordering:
#                        flat_array = flat_array[self.natural_order]
#                else:
#                    # extract a flattened array of the i-th level.
#                    idx = [slice(None)] * input_data.ndim
#                    idx[level_index] = i
#                    subarray = input_data[tuple(idx)]
#                    reshape_dims = subarray.shape
#                    flat_array = np.asarray(subarray).flatten()
#                    if self.use_natural_ordering:
#                        flat_array = flat_array[self.natural_order]
#                    
#                    if (prod(reshape_dims) != len(flat_array)):
#                        print(f"Error 1: reshape_dims {reshape_dims} does not match length of flat_array {len(flat_array)} for variable {variable} at level {i}.")
#                        return input_data, -1, real_info_per_bit
#                    result[tuple(idx)] = flat_array.reshape(reshape_dims)
#
#                real_info_per_bit[i] = real_info.bitwise_real_information(
#                    flat_array, len(flat_array), self.real_info_config_path
#                )
#                    
#                shave_tolerance = self.real_info_tol
#
#                if variable in self.real_info_per_variable:
#                    shave_tolerance = self.real_info_per_variable[variable]
#
#                if self.n_bits_to_shave_default == -1:
#                    if timestep % self.real_info_eval_freq == 0:
#                        if level_index == -1:
#                            self.bits_to_shave[i] = real_info.pick_bits_to_shave_binary_search( flat_array, len(flat_array), shave_tolerance, self.bits_to_shave[0], self.real_info_config_path)
#                        else:
#                            self.bits_to_shave[i] = real_info.pick_bits_to_shave_binary_search( flat_array, len(flat_array), shave_tolerance, self.bits_to_shave[i], self.real_info_config_path)
#                else:
#                    self.bits_to_shave[i] = self.n_bits_to_shave_default
#                # XXX: Hack, limit the number of bits to shave to 15
#                self.bits_to_shave[i] = min(self.bits_to_shave[i], 15)
#            
#                tmp_data = real_info.shave(flat_array, len(flat_array), self.bits_to_shave[i])
#
#                if level_index == -1:
#                    if (prod(reshape_dims) != len(tmp_data)):
#                        print(f"Error 2: reshape_dims {reshape_dims} does not match length of tmp_data {len(tmp_data)} for variable {variable}.")
#                        return input_data, -1, real_info_per_bit
#                    if self.use_natural_ordering:
#                        result = tmp_data[self.permute_order].reshape(reshape_dims)
#                    else:
#                        result = tmp_data.reshape(reshape_dims)
#                else:
#                    if (prod(reshape_dims) != len(tmp_data)):
#                        print(f"Error 3: reshape_dims {reshape_dims} does not match length of tmp_data {len(tmp_data)} for variable {variable} at level {i}.")
#                        return input_data, -1, real_info_per_bit
#                    if self.use_natural_ordering:
#                        result[tuple(idx)] = tmp_data[self.permute_order].reshape(reshape_dims)
#                    else:
#                        result[tuple(idx)] = tmp_data.reshape(reshape_dims)
#            return result, np.asarray(self.bits_to_shave), real_info_per_bit
#        else:
#            return input_data, np.zeros(n_levels, dtype=np.int32), real_info_per_bit


#!/usr/bin/env python
"""
real_info_processor.py

Handles real information compression and bit shaving for floating-point data.
"""
import copy
import hashlib
import logging
import math
from contextlib import contextmanager
from time import perf_counter
import numpy as np
import sys
import yaml
from pathlib import Path
from typing import Any, Optional

from gents.dimensions import LEVEL_DIMENSIONS

# Add path to access the real_info module from real-information package
sys.path.insert(1, str(Path(__file__).parent.parent.parent / 'install' / 'real-information'))
import real_info

logger = logging.getLogger(__name__)
QUALITY_DECISIONS = {"within_cap": 0, "override_accepted": 1,
                     "cap_fallback": 2, "invalid_score_fallback": 3,
                     "ri_accepted": 4, "backoff_accepted": 5, "zero_fallback": 6,
                     "cached": 7, "unscorable_preserved": 8}

def prod(iterable):
    """
    Compute the product of elements in an iterable.
    
    :param iterable: An iterable of numbers
    :return: The product of the numbers
    """
    result = 1
    for x in iterable:
        result *= x
    return result


class RealInfoProcessor:
    """
    Processor for real information-based data compression.
    
    This class handles the shaving of least significant bits from floating-point
    data while preserving real information based on a specified tolerance.
    """
    
    def __init__(self, config_path: Optional[str] = None, n_bits_to_shave: Optional[int] = -1):
        """
        Initialize the RealInfoProcessor.
        
        :param config_path: Path to YAML configuration file containing real info settings
        """
        config = {}
        if config_path is not None:
            with open(config_path, 'r') as stream:
                config = yaml.safe_load(stream) or {}
        if not isinstance(config, dict):
            raise ValueError("Real-information configuration must be a mapping")
        self.real_info_flag = config.get('use_real_info', False)
        self.real_info_tol = config.get('default_real_info', 0.99)
        self.fixed_point = config.get('fixed_point', False)
        self.cap_policy = config.get('cap_policy', 'hard')
        if self.cap_policy not in ('hard', 'dssim_override', 'dssim_backoff'):
            raise ValueError("cap_policy must be hard, dssim_override, or dssim_backoff")
        self.dssim_threshold = config.get('dssim_threshold', 0.995)
        self.dssim_unscorable = config.get('dssim_unscorable', 'error')
        if self.dssim_unscorable not in ('error', 'preserve'):
            raise ValueError("dssim_unscorable must be error or preserve")
        if (isinstance(self.dssim_threshold, bool) or not isinstance(self.dssim_threshold, (int, float)) or
                not math.isfinite(self.dssim_threshold) or not 0 <= self.dssim_threshold <= 1):
            raise ValueError("dssim_threshold must be finite and between 0 and 1")
        self.dssim_steps = {}
        for axis in ('latitude', 'longitude'):
            value = config.get(f'dssim_{axis}_step')
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or
                                      not math.isfinite(value) or value <= 0):
                raise ValueError(f"dssim_{axis}_step must be positive and finite")
            self.dssim_steps[f'{axis}_step'] = value
        self.real_info_per_variable = {}
        self.max_shave_bits = self._validate_cap(config.get('max_shave_bits'))
        self.max_shave_bits_per_variable = {}
        variables = config.get('variables', [])
        if not isinstance(variables, list):
            raise ValueError("variables must be a list of variable mappings")
        for item in variables:
            if not isinstance(item, dict) or not isinstance(item.get('var_name'), str) or not item['var_name']:
                raise ValueError("Each variable mapping needs a nonempty var_name")
            name = item['var_name']
            if name in self.real_info_per_variable:
                raise ValueError(f"Duplicate variable settings for {name}")
            self.real_info_per_variable[name] = item.get('real_info', self.real_info_tol)
            if 'max_shave_bits' in item:
                self.max_shave_bits_per_variable[name] = self._validate_cap(item['max_shave_bits'])
        self.real_info_eval_freq = config.get('real_info_eval_freq', 1)
        if type(self.real_info_eval_freq) is not int or self.real_info_eval_freq < 1:
            raise ValueError("real_info_eval_freq must be a positive integer")
        self.use_natural_ordering = config.get('use_natural_ordering', True)
        self.n_bits_to_shave_default = config.get('shave_bits', n_bits_to_shave)
        if type(self.n_bits_to_shave_default) is not int or not -1 <= self.n_bits_to_shave_default <= 63:
            raise ValueError("shave_bits must be -1 (adaptive), or an integer from 0 to 63")
        if self.cap_policy in ('dssim_override', 'dssim_backoff') and (
                not self.real_info_flag or self.n_bits_to_shave_default != -1):
            raise ValueError(f"{self.cap_policy} requires adaptive real-information selection")
        self.bits_to_shave = []
        self.natural_order = []
        self.permute_order = []
        self.real_info_config_path = str(config_path) if config_path is not None else None
        self._quality_scorer = None
        self._quality_grid_key = None
        self.reset_output_state()

    @staticmethod
    def _validate_cap(value):
        if value is not None and (type(value) is not int or not 0 <= value <= 63):
            raise ValueError("max_shave_bits must be null or an integer from 0 to 63")
        return value

    def resolved_cap(self, variable, dtype):
        cap = self.max_shave_bits_per_variable.get(variable, self.max_shave_bits)
        maximum = 63 if self.fixed_point else np.finfo(dtype).nmant
        if cap is not None and cap > maximum:
            raise ValueError(f"max_shave_bits for {variable} exceeds the representation limit {maximum}")
        return cap

    def reset_timings(self):
        """Start a fresh output-file summary without retaining per-level records."""
        self.timings = {}
        self.last_timing = None

    def reset_output_state(self):
        """Separate output files/variables while retaining reusable grid geometry."""
        self.reset_timings()
        self._ri_recommendations = {}
        self.last_quality = None

    def quality_snapshot(self):
        return copy.deepcopy(self.last_quality)

    def _prepare_dssim(self, dataset, dims, input_shape, level_index):
        spatial = [name for index, name in enumerate(dims)
                   if name != 'time' and index != level_index]
        if spatial != ['ncol']:
            from gents.spatial_quality import MOM6DSSIMScorer
            shape = tuple(input_shape[dims.index(name)] for name in spatial)
            key = ('native_mom6', tuple(spatial), shape)
            if self._quality_scorer is None or key != self._quality_grid_key:
                scorer = MOM6DSSIMScorer(spatial, shape)
                if not scorer.scorable and self.dssim_unscorable == 'error':
                    raise ValueError("DSSIM requires spatial dimension ncol or a MOM6 grid "
                                     "with more than ten cells on each horizontal axis")
                if scorer.scorable and self.use_natural_ordering:
                    raise ValueError("MOM6 DSSIM requires use_natural_ordering: false")
                self._quality_scorer, self._quality_grid_key = scorer, key
            return self._quality_scorer
        try:
            latitude, longitude = (np.asarray(dataset.get_var_vals(name)) for name in ('lat', 'lon'))
        except (KeyError, AttributeError) as error:
            raise ValueError("DSSIM policies require lat(ncol) and lon(ncol) coordinates") from error
        if latitude.ndim != 1 or longitude.shape != latitude.shape or len(latitude) != input_shape[dims.index('ncol')]:
            raise ValueError("Online DSSIM needs matching lat(ncol)/lon(ncol) coordinates")
        identity = hashlib.sha256()
        for values in (latitude, longitude):
            identity.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
        key = (identity.hexdigest(), tuple(self.dssim_steps.values()))
        if self._quality_scorer is None or key != self._quality_grid_key:
            from gents.spatial_quality import cached_ncol_scorer
            self._quality_scorer = cached_ncol_scorer(key, latitude, longitude, **self.dssim_steps)
            self._quality_grid_key = key
            # Natural ordering must follow the same source grid as the scorer.
            self.natural_order, self.permute_order = [], []
        return self._quality_scorer

    def timing_summary(self, variable):
        return copy.deepcopy(self.timings.get(variable, {}))

    @contextmanager
    def _time_phase(self, name):
        """Accumulate a phase's elapsed time, including calls that raise."""
        started = perf_counter()
        failed = True
        try:
            yield
            failed = False
        finally:
            phase = self._timing_phases[name]
            phase['seconds'] += perf_counter() - started
            phase['calls'] += 1
            phase['failed_calls'] += int(failed)

    def _dssim_backoff(self, original, candidate, recommended, scorer, attrs):
        """Return a verified candidate, binary-searching below a failed RI count.

        Every trial shaves the original data. A passing zero-bit reference anchors
        the search; only scored, passing arrays can replace it. DSSIM need not be
        monotonic, so this finds a passing count without promising a global maximum.
        """
        source = original[self.permute_order] if self.use_natural_ordering else original
        evaluations = 0

        def score(values):
            nonlocal evaluations
            spatial = values[self.permute_order] if self.use_natural_ordering else values
            with self._time_phase('dssim_score'):
                value = scorer.score(source, spatial, attrs=attrs)
            evaluations += 1
            return value

        def passes(value):
            return np.isfinite(value) and value >= self.dssim_threshold

        initial_score = score(candidate)
        if passes(initial_score):
            return recommended, candidate, initial_score, initial_score, evaluations, 'ri_accepted'

        # Preserve the source exactly at zero, including in fixed-point mode.
        with self._time_phase('shave'):
            best = original.copy()
        best_score = score(best)
        if not passes(best_score):
            if self.dssim_unscorable == 'preserve':
                return 0, best, initial_score, best_score, evaluations, 'unscorable_preserved'
            raise ValueError("Unshaved reference does not meet the DSSIM threshold; "
                             "cannot establish a passing zero-bit fallback")
        low, high = 0, recommended
        while high - low > 1:
            trial = (low + high) // 2
            with self._time_phase('shave'):
                values = real_info.shave(original, len(original), trial, self.real_info_config_path)
            trial_score = score(values)
            if passes(trial_score):
                low, best, best_score = trial, values, trial_score
            else:
                high = trial
        decision = 'backoff_accepted' if low else 'zero_fallback'
        return low, best, initial_score, best_score, evaluations, decision

    @staticmethod
    def is_float_type(x: Any) -> bool:
        """
        Check if a type or dtype is a floating-point type.
        
        :param x: Type or dtype to check
        :return: True if x is a floating-point type, False otherwise
        """
        if x is float:
            return True
        elif x == "float32":
            return True
        elif x == "float64":
            return True
        try:
            return issubclass(x, np.floating)
        except TypeError:
            return False

    def get_natural_ordering(self, input_data, dataset):# -> np.ndarray:
        """
        Reorder the input data to longitude-major order. 
        
        :param dataset: Input data array
        :return: indices that would sort the data in longitude-major order
        """

        lon = dataset.get_var_vals("lon")
        lat = dataset.get_var_vals("lat")
        lon_lat = zip(lon, lat)
        self.natural_order = sorted(range(len(lon)), key=lambda i: (lon[i], lat[i]))
        self.permute_order = [None] * len(self.natural_order)
        for natural_index, original_index in enumerate(self.natural_order):
            self.permute_order[original_index] = natural_index

    
    def shave_data(self, input_data: np.ndarray, input_dataset, variable: str, dims: np.ndarray, bits_shaved: np.ndarray, timestep: int, time_chunk_size = 1, n_bits_to_shave = -1) -> (np.ndarray, np.ndarray):
        """Time the complete shaving operation, grouped by selection mode.

        The bit_selection phase includes all trial shaves and information
        calculations within the selector. DSSIM preparation and scoring are
        measured separately; scoring includes candidate regridding/CF decoding.
        The shave phase covers direct fixed, cached, and fallback operations.
        Timing totals across workers are accumulated call time, not job walltime.
        """
        started = perf_counter()
        self._timing_mode = 'bypass'
        self._timing_cap = None
        self._timing_dtype = None
        self._timing_phases = {
            name: {'calls': 0, 'seconds': 0.0, 'failed_calls': 0}
            for name in ('bit_selection', 'dssim_prepare', 'dssim_score', 'shave')
        }
        self.last_quality = None
        failed = True
        result = None
        try:
            result = self._shave_data(input_data, input_dataset, variable, dims,
                                      bits_shaved, timestep, time_chunk_size, n_bits_to_shave)
            failed = False
            return result
        except BaseException:
            self._ri_recommendations.pop(variable, None)
            raise
        finally:
            elapsed = perf_counter() - started
            record = self.timings.setdefault(variable, {'modes': {}, 'calls': 0, 'seconds': 0.0})
            record.update(max_shave_bits=self._timing_cap, fixed_point=bool(self.fixed_point),
                          cap_policy=self.cap_policy, dssim_threshold=self.dssim_threshold,
                          dtype=self._timing_dtype,
                          real_info_tolerance=self.real_info_per_variable.get(variable, self.real_info_tol),
                          requested_shave_bits=self.n_bits_to_shave_default,
                          real_info_eval_freq=self.real_info_eval_freq,
                          effective_real_info_eval_freq=self.real_info_eval_freq)
            record['calls'] += 1
            record['seconds'] += elapsed
            phases = record.setdefault('phases', {})
            for name, measured in self._timing_phases.items():
                phase = phases.setdefault(name, {'calls': 0, 'seconds': 0.0, 'failed_calls': 0})
                for field, value in measured.items():
                    phase[field] += value
            mode = record['modes'].setdefault(self._timing_mode, {'calls': 0, 'seconds': 0.0, 'failed_calls': 0})
            mode['calls'] += 1
            mode['seconds'] += elapsed
            mode['failed_calls'] += int(failed)
            if not failed:
                counts = np.asarray(result[1])
                minimum, maximum = int(counts.min()), int(counts.max())
                record['min_bits_shaved'] = min(record.get('min_bits_shaved', minimum), minimum)
                record['max_bits_shaved'] = max(record.get('max_bits_shaved', maximum), maximum)
                if self.last_quality is not None:
                    decisions = record.setdefault('decisions', {name: 0 for name in QUALITY_DECISIONS})
                    codes = self.last_quality['shave_decision']
                    for name, code in QUALITY_DECISIONS.items():
                        decisions[name] += int(np.count_nonzero(codes == code))
                    record['dssim_grid'] = self._quality_scorer.metadata()
            self.last_timing = {'mode': self._timing_mode, 'seconds': elapsed, 'failed': failed,
                                'phases': copy.deepcopy(self._timing_phases)}

    def _shave_data(self, input_data: np.ndarray, input_dataset, variable: str, dims: np.ndarray, bits_shaved: np.ndarray, timestep: int, time_chunk_size = 1, n_bits_to_shave = -1) -> (np.ndarray, np.ndarray):
        """
        Apply real information-based bit shaving to input data.
        
        Shaves least significant bits from floating-point data while preserving
        information content based on the configured tolerance.
        If shave_bits is configured, shave that many bits without searching.
        
        :param input_data: Input data array to be shaved
        :param input_dataset: Dataset object containing metadata (must have get_var_dtype method)
        :param variable: Name of the variable being processed
        :param dims: Dimensions of the input data
        :param timestep: Current timestep
        :return: Shaved data array (or original data if shaving is disabled or data is non-float)
        """

        # If we're going to be shaving data it must be on a per-snapshot basis. 
        # Note: if parameter isn't passed, it is assumed a time-independent variable is passed in, hence no need to check.
        assert(time_chunk_size == 1) 

        input_dtype = input_dataset.get_var_dtype(variable)
        self._timing_dtype = str(np.dtype(input_dtype))

        level_index = -1
        for dimension in LEVEL_DIMENSIONS:
            if dimension in dims:
                level_index = dims.index(dimension)
                break

        if not self.real_info_flag or not self.is_float_type(input_dtype):
            return input_data, np.zeros(input_data.shape[level_index] if level_index != -1 else 1, dtype=np.int32)
        backoff = self.cap_policy == 'dssim_backoff'
        self._timing_mode = ('fixed' if self.n_bits_to_shave_default != -1 else
                             'selection' if timestep % self.real_info_eval_freq == 0 else 'cached')
        # Backoff uses the RI recommendation as its upper bound, not fallback caps.
        cap = None if backoff else self.resolved_cap(variable, input_dtype)
        self._timing_cap = cap
        override = self.cap_policy == 'dssim_override'
        quality_enabled = override or backoff
        if override and cap is None:
            raise ValueError(f"dssim_override needs a fallback cap for {variable}")
        physical_maximum = 63 if self.fixed_point else np.finfo(input_dtype).nmant
        if cap is None and self.n_bits_to_shave_default > physical_maximum:
            raise ValueError(f"shave_bits for {variable} exceeds the representation limit {physical_maximum}")
        result = np.zeros(np.shape(input_data), dtype=input_dtype)

        n_levels = 1 # Default to 1 if no level dimension is present
        if level_index != -1:
            n_levels = input_data.shape[level_index]
        reevaluate = timestep % self.real_info_eval_freq == 0
        if quality_enabled:
            cached = self._ri_recommendations.get(variable)
            if timestep == 0 or cached is None or cached.shape != (n_levels,):
                cached = np.zeros(n_levels, dtype=np.int32)
                reevaluate = True
            self._timing_mode = 'selection' if reevaluate else 'cached'
            recommendations = cached.copy()

        scorer = None
        if override or (backoff and reevaluate):
            with self._time_phase('dssim_prepare'):
                scorer = self._prepare_dssim(input_dataset, dims, input_data.shape, level_index)
        score_attrs = input_dataset.get_var_attrs(variable) if scorer is not None else None

        if quality_enabled:
            self.last_quality = {'ri_recommended_bits': np.zeros(n_levels, dtype=np.int32),
                                 'dssim_candidate': np.full(n_levels, np.nan),
                                 'shave_decision': np.zeros(n_levels, dtype=np.int8)}
            if backoff:
                self.last_quality.update(dssim_final=np.full(n_levels, np.nan),
                                         dssim_evaluations=np.zeros(n_levels, dtype=np.int32))
            unscorable = scorer is not None and getattr(scorer, 'scorable', True) is False
            cached_preservation = backoff and not reevaluate and np.all(recommendations == -1)
            if unscorable or cached_preservation:
                # Scalars and thin sections have no valid cropped 2D score.
                self.last_quality['ri_recommended_bits'].fill(-1)
                self.last_quality['shave_decision'].fill(QUALITY_DECISIONS['unscorable_preserved'])
                self._ri_recommendations[variable] = np.full(n_levels, -1, dtype=np.int32)
                self._timing_mode = 'preserve'
                return input_data, np.zeros(n_levels, dtype=np.int32)

        # Preparing a new DSSIM grid clears the spatial permutation.
        if self.use_natural_ordering and (len(self.natural_order) == 0):
            self.get_natural_ordering(input_data, input_dataset)

        if self.real_info_flag and self.is_float_type(input_dtype):
            self.bits_to_shave = np.asarray(bits_shaved, dtype=np.int32).copy()
            if self.bits_to_shave.shape != (n_levels,):
                raise ValueError(f"Expected {n_levels} previous bit counts for {variable}")
            for i in range(n_levels):
                reshape_dims = input_data.shape
                idx = []
                if level_index == -1:
                    flat_array = np.asarray(input_data).flatten()
                    if self.use_natural_ordering:
                        flat_array = flat_array[self.natural_order]
                else:
                    # extract a flattened array of the i-th level.
                    idx = [slice(None)] * input_data.ndim
                    idx[level_index] = i
                    subarray = input_data[tuple(idx)]
                    reshape_dims = subarray.shape
                    flat_array = np.asarray(subarray).flatten()
                    if self.use_natural_ordering:
                        flat_array = flat_array[self.natural_order]
                    
                if prod(reshape_dims) != len(flat_array):
                    raise ValueError(
                        f"Spatial ordering for {variable}, timestep {timestep}, level {i}: "
                        f"expected {prod(reshape_dims)} values for shape {reshape_dims}, "
                        f"got {len(flat_array)}."
                    )

                shave_tolerance = self.real_info_tol

                if variable in self.real_info_per_variable:
                    shave_tolerance = self.real_info_per_variable[variable]

                previous = int(recommendations[i] if override else self.bits_to_shave[i])
                limit = physical_maximum if override or cap is None else cap
                previous = max(0, min(previous, limit))
                if self.n_bits_to_shave_default == -1:
                    if reevaluate:
                        options = {'max_shave_bits': physical_maximum} if quality_enabled else ({} if cap is None else {'max_shave_bits': cap})
                        with self._time_phase('bit_selection'):
                            self.bits_to_shave[i], tmp_data = real_info.pick_bits_to_shave_binary_search(
                                flat_array, len(flat_array), shave_tolerance, previous,
                                self.real_info_config_path, **options)
                    else:
                        self.bits_to_shave[i] = previous
                        with self._time_phase('shave'):
                            tmp_data = (flat_array.copy() if backoff and previous == 0 else
                                        real_info.shave(flat_array, len(flat_array), previous, self.real_info_config_path))
                else:
                    self.bits_to_shave[i] = min(self.n_bits_to_shave_default, limit)
                    with self._time_phase('shave'):
                        tmp_data = real_info.shave(flat_array, len(flat_array), int(self.bits_to_shave[i]), self.real_info_config_path)

                if override:
                    recommended = int(self.bits_to_shave[i])
                    recommendations[i] = recommended
                    self.last_quality['ri_recommended_bits'][i] = recommended
                    if recommended > cap:
                        # The score is spatial: undo the RI permutation before regridding.
                        source = flat_array[self.permute_order] if self.use_natural_ordering else flat_array
                        candidate = tmp_data[self.permute_order] if self.use_natural_ordering else tmp_data
                        with self._time_phase('dssim_score'):
                            score = scorer.score(source, candidate, attrs=score_attrs)
                        self.last_quality['dssim_candidate'][i] = score
                        if np.isfinite(score) and score > self.dssim_threshold:
                            decision = 'override_accepted'
                        else:
                            decision = 'cap_fallback' if np.isfinite(score) else 'invalid_score_fallback'
                            self.bits_to_shave[i] = cap
                            with self._time_phase('shave'):
                                tmp_data = real_info.shave(flat_array, len(flat_array), cap, self.real_info_config_path)
                            if not np.isfinite(score):
                                logger.warning("Invalid DSSIM score for %s, timestep %s, level %s; using cap %s",
                                               variable, timestep, i, cap)
                        self.last_quality['shave_decision'][i] = QUALITY_DECISIONS[decision]

                elif backoff and reevaluate:
                    recommended = int(self.bits_to_shave[i])
                    recommendations[i] = recommended
                    count, tmp_data, initial, final, evaluations, decision = self._dssim_backoff(
                        flat_array, tmp_data, recommended, scorer, score_attrs)
                    self.bits_to_shave[i] = count
                    self.last_quality['ri_recommended_bits'][i] = recommended
                    self.last_quality['dssim_candidate'][i] = initial
                    self.last_quality['dssim_final'][i] = final
                    self.last_quality['dssim_evaluations'][i] = evaluations
                    self.last_quality['shave_decision'][i] = QUALITY_DECISIONS[decision]

                elif backoff:
                    self.last_quality['ri_recommended_bits'][i] = recommendations[i]
                    self.last_quality['shave_decision'][i] = QUALITY_DECISIONS['cached']

                if prod(reshape_dims) != len(tmp_data):
                    raise ValueError(
                        f"Shaved data for {variable}, timestep {timestep}, level {i}: "
                        f"expected {prod(reshape_dims)} values for shape {reshape_dims}, "
                        f"got {len(tmp_data)}."
                    )
                if level_index == -1:
                    if self.use_natural_ordering:
                        result = tmp_data[self.permute_order].reshape(reshape_dims)
                    else:
                        result = tmp_data.reshape(reshape_dims)
                else:
                    if self.use_natural_ordering:
                        result[tuple(idx)] = tmp_data[self.permute_order].reshape(reshape_dims)
                    else:
                        result[tuple(idx)] = tmp_data.reshape(reshape_dims)
            if quality_enabled:
                self._ri_recommendations[variable] = recommendations
            return result, np.asarray(self.bits_to_shave)
        else:
            return input_data, [np.int32(0)]
