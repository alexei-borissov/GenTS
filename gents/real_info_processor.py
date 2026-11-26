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
from dataclasses import dataclass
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


@dataclass
class _ShaveState:
    variable: str
    timestep: int
    level_index: int
    n_levels: int
    cap: Optional[int]
    physical_maximum: int
    reevaluate: bool
    override: bool
    backoff: bool
    recommendations: Optional[np.ndarray]
    scorer: Any
    score_attrs: Any

    @property
    def quality_enabled(self):
        return self.override or self.backoff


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
        """Store permutations between source order and longitude-major order.

        :param input_data: Snapshot (currently unused).
        :param dataset: Dataset supplying ``lon`` and ``lat`` coordinates.
        :return: None. Updates ``natural_order`` and its inverse ``permute_order``.
        """

        lon = dataset.get_var_vals("lon")
        lat = dataset.get_var_vals("lat")
        lon_lat = zip(lon, lat)
        self.natural_order = sorted(range(len(lon)), key=lambda i: (lon[i], lat[i]))
        self.permute_order = [None] * len(self.natural_order)
        for natural_index, original_index in enumerate(self.natural_order):
            self.permute_order[original_index] = natural_index

    
    def shave_data(self, input_data: np.ndarray, input_dataset, variable: str, dims: np.ndarray, bits_shaved: np.ndarray, timestep: int, time_chunk_size = 1, n_bits_to_shave = -1) -> (np.ndarray, np.ndarray):
        """Shave a single snapshot and record timings by selection mode.

        :param input_data: Snapshot values, including the time dimension if present.
        :param input_dataset: Dataset providing variable dtype, attributes and
            coordinates used for ordering and optional quality scoring.
        :param variable: Variable name used for configuration and diagnostics.
        :param dims: Dimension names in input array order.
        :param bits_shaved: Previous counts, one per level (one if no level axis).
        :param timestep: Zero-based snapshot index for the evaluation frequency.
        :param time_chunk_size: Must be 1; multiple snapshots are not supported.
        :param n_bits_to_shave: Retained for compatibility; selection uses the
            configured ``shave_bits`` or constructor default instead.
        :return: ``(values, counts)`` with values in the original shape and
            ordering and a one-dimensional count array of length equal to the
            number of levels, or one when there is no level dimension.

        Adaptive selection runs at ``real_info_eval_freq`` intervals and uses
        previous counts between evaluations. DSSIM policies also cache RI
        recommendations per variable; resetting output state clears that cache.
        Disabled real-information processing or non-floating inputs pass through
        unchanged with zero counts.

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

    def _resolve_shave_state(self, input_data, input_dataset, variable, dims,
                             timestep, input_dtype, level_index):
        """Resolve per-snapshot selection and quality policy state."""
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
        n_levels = input_data.shape[level_index] if level_index != -1 else 1
        reevaluate = timestep % self.real_info_eval_freq == 0
        recommendations = None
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
        return _ShaveState(variable, timestep, level_index, n_levels, cap, physical_maximum,
                           reevaluate, override, backoff, recommendations, scorer, score_attrs)

    def _initialize_quality(self, state):
        """Initialize diagnostics and report whether the whole snapshot is preserved."""
        if not state.quality_enabled:
            return False
        self.last_quality = {'ri_recommended_bits': np.zeros(state.n_levels, dtype=np.int32),
                             'dssim_candidate': np.full(state.n_levels, np.nan),
                             'shave_decision': np.zeros(state.n_levels, dtype=np.int8)}
        if state.backoff:
            self.last_quality.update(dssim_final=np.full(state.n_levels, np.nan),
                                     dssim_evaluations=np.zeros(state.n_levels, dtype=np.int32))
        unscorable = state.scorer is not None and getattr(state.scorer, 'scorable', True) is False
        cached_preservation = (state.backoff and not state.reevaluate
                               and np.all(state.recommendations == -1))
        if unscorable or cached_preservation:
            self.last_quality['ri_recommended_bits'].fill(-1)
            self.last_quality['shave_decision'].fill(QUALITY_DECISIONS['unscorable_preserved'])
            self._ri_recommendations[state.variable] = np.full(state.n_levels, -1, dtype=np.int32)
            self._timing_mode = 'preserve'
            return True
        return False

    def _flatten_level(self, input_data, state, level):
        """Flatten one level in RI order, retaining the shape and output index."""
        index = [slice(None)] * input_data.ndim
        if state.level_index != -1:
            index[state.level_index] = level
            subarray = input_data[tuple(index)]
        else:
            subarray = input_data
        shape = subarray.shape
        flat = np.asarray(subarray).flatten()
        if self.use_natural_ordering:
            flat = flat[self.natural_order]
        if prod(shape) != len(flat):
            raise ValueError(
                f"Spatial ordering for {state.variable}, timestep {state.timestep}, level {level}: "
                f"expected {prod(shape)} values for shape {shape}, got {len(flat)}."
            )
        return flat, shape, tuple(index)

    def _select_level(self, flat, state, level):
        """Select or reuse a count and return the candidate matching it."""
        previous = int(state.recommendations[level] if state.override else self.bits_to_shave[level])
        limit = state.physical_maximum if state.override or state.cap is None else state.cap
        previous = max(0, min(previous, limit))
        if self.n_bits_to_shave_default == -1:
            if state.reevaluate:
                options = ({'max_shave_bits': state.physical_maximum} if state.quality_enabled else
                           ({} if state.cap is None else {'max_shave_bits': state.cap}))
                tolerance = self.real_info_per_variable.get(state.variable, self.real_info_tol)
                with self._time_phase('bit_selection'):
                    self.bits_to_shave[level], candidate = real_info.pick_bits_to_shave_binary_search(
                        flat, len(flat), tolerance, previous, self.real_info_config_path, **options)
                return candidate
            self.bits_to_shave[level] = previous
            with self._time_phase('shave'):
                return (flat.copy() if state.backoff and previous == 0 else
                        real_info.shave(flat, len(flat), previous, self.real_info_config_path))

        self.bits_to_shave[level] = min(self.n_bits_to_shave_default, limit)
        with self._time_phase('shave'):
            return real_info.shave(flat, len(flat), int(self.bits_to_shave[level]), self.real_info_config_path)

    def _apply_quality_policy(self, flat, candidate, state, level):
        """Apply DSSIM policy and record the per-level decision and scores."""
        if state.override:
            recommended = int(self.bits_to_shave[level])
            state.recommendations[level] = recommended
            self.last_quality['ri_recommended_bits'][level] = recommended
            if recommended > state.cap:
                source = flat[self.permute_order] if self.use_natural_ordering else flat
                spatial_candidate = candidate[self.permute_order] if self.use_natural_ordering else candidate
                with self._time_phase('dssim_score'):
                    score = state.scorer.score(source, spatial_candidate, attrs=state.score_attrs)
                self.last_quality['dssim_candidate'][level] = score
                if np.isfinite(score) and score > self.dssim_threshold:
                    decision = 'override_accepted'
                else:
                    decision = 'cap_fallback' if np.isfinite(score) else 'invalid_score_fallback'
                    self.bits_to_shave[level] = state.cap
                    with self._time_phase('shave'):
                        candidate = real_info.shave(flat, len(flat), state.cap, self.real_info_config_path)
                    if not np.isfinite(score):
                        logger.warning("Invalid DSSIM score for %s, timestep %s, level %s; using cap %s",
                                       state.variable, state.timestep, level, state.cap)
                self.last_quality['shave_decision'][level] = QUALITY_DECISIONS[decision]
        elif state.backoff and state.reevaluate:
            recommended = int(self.bits_to_shave[level])
            state.recommendations[level] = recommended
            count, candidate, initial, final, evaluations, decision = self._dssim_backoff(
                flat, candidate, recommended, state.scorer, state.score_attrs)
            self.bits_to_shave[level] = count
            self.last_quality['ri_recommended_bits'][level] = recommended
            self.last_quality['dssim_candidate'][level] = initial
            self.last_quality['dssim_final'][level] = final
            self.last_quality['dssim_evaluations'][level] = evaluations
            self.last_quality['shave_decision'][level] = QUALITY_DECISIONS[decision]
        elif state.backoff:
            self.last_quality['ri_recommended_bits'][level] = state.recommendations[level]
            self.last_quality['shave_decision'][level] = QUALITY_DECISIONS['cached']
        return candidate

    def _restore_level(self, candidate, shape, state, level):
        """Validate a candidate and restore the original spatial ordering."""
        if prod(shape) != len(candidate):
            raise ValueError(
                f"Shaved data for {state.variable}, timestep {state.timestep}, level {level}: "
                f"expected {prod(shape)} values for shape {shape}, got {len(candidate)}."
            )
        if self.use_natural_ordering:
            candidate = candidate[self.permute_order]
        return candidate.reshape(shape)

    def _shave_data(self, input_data: np.ndarray, input_dataset, variable: str, dims: np.ndarray,
                    bits_shaved: np.ndarray, timestep: int, time_chunk_size=1, n_bits_to_shave=-1):
        """Shave one snapshot and return its data and per-level bit counts."""
        assert(time_chunk_size == 1)
        input_dtype = input_dataset.get_var_dtype(variable)
        self._timing_dtype = str(np.dtype(input_dtype))
        level_index = next((dims.index(dim) for dim in LEVEL_DIMENSIONS if dim in dims), -1)
        n_levels = input_data.shape[level_index] if level_index != -1 else 1
        if not self.real_info_flag or not self.is_float_type(input_dtype):
            return input_data, np.zeros(n_levels, dtype=np.int32)

        state = self._resolve_shave_state(
            input_data, input_dataset, variable, dims, timestep, input_dtype, level_index)
        result = np.zeros(np.shape(input_data), dtype=input_dtype)
        if self._initialize_quality(state):
            return input_data, np.zeros(n_levels, dtype=np.int32)

        if self.use_natural_ordering and len(self.natural_order) == 0:
            self.get_natural_ordering(input_data, input_dataset)
        self.bits_to_shave = np.asarray(bits_shaved, dtype=np.int32).copy()
        if self.bits_to_shave.shape != (n_levels,):
            raise ValueError(f"Expected {n_levels} previous bit counts for {variable}")
        for level in range(n_levels):
            flat, shape, index = self._flatten_level(input_data, state, level)
            candidate = self._select_level(flat, state, level)
            candidate = self._apply_quality_policy(flat, candidate, state, level)
            restored = self._restore_level(candidate, shape, state, level)
            if level_index == -1:
                result = restored
            else:
                result[index] = restored
        if state.quality_enabled:
            self._ri_recommendations[variable] = state.recommendations
        return result, np.asarray(self.bits_to_shave)
