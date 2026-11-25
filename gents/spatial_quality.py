"""Shared online/offline DSSIM calculation; imported only when scoring is needed."""

from collections import OrderedDict
from math import prod as math_prod
import re
import numpy as np
import xarray as xr
import ldcpy

from .latlon_regrid import (source_coordinates, prepare_linear_regrid,
                           interpolate_ncol_linear)

_SCORERS = OrderedDict()


def mom6_horizontal_dimensions(dimensions):
    """Find native MOM6 axes, including staggered and section subset names."""
    y = [dim for dim in dimensions if re.fullmatch(r'y[hq](?:_sub\d+)?', dim)]
    x = [dim for dim in dimensions if re.fullmatch(r'x[hq](?:_sub\d+)?', dim)]
    return (y[0], x[0]) if len(y) == len(x) == 1 else None


def normalize_mom6_grid(field):
    """Expose native index axes to ldcpy without interpolation or value changes.

    The lat/lon labels are the metric API's axis names, not a conversion from
    the MOM6 tripolar grid to geographic latitude/longitude. Scalar diagnostics
    get singleton axes; DSSIM remains undefined for these and thin sections.
    """
    axes = mom6_horizontal_dimensions(field.dims)
    if axes:
        result = field.rename({axes[0]: 'lat', axes[1]: 'lon'})
    elif 'scalar_axis' in field.dims:
        result = field.rename(scalar_axis='lat').expand_dims(lon=[0])
    else:
        raise ValueError(f"Unsupported native MOM6 dimensions: {field.dims}")
    # ldcpy discovers axes through CF metadata even for unweighted image metrics.
    # These are transient API coordinates; the saved MOM6 coordinates stay native.
    for name, standard, axis in (('lat', 'latitude', 'Y'), ('lon', 'longitude', 'X')):
        coordinate = (result[name] if name in result.coords else
                      xr.DataArray(np.arange(result.sizes[name]), dims=name))
        coordinate = coordinate.copy(deep=False).assign_attrs(
            standard_name=standard, axis=axis,
            comment='Native MOM6 metric axis; no geographic regridding performed')
        result = result.assign_coords({name: coordinate})
    result.attrs = {**result.attrs, 'grid_layout': 'native_mom6'}
    return result


def decode_metric_fields(pair, attrs):
    """Match offline CF decoding while leaving the saved raw values intact."""
    decoding = {key: value for key, value in (attrs or {}).items()
                if key in ('_FillValue', 'missing_value', 'scale_factor', 'add_offset', '_Unsigned')}
    if decoding:
        pair.attrs.update(decoding)
        pair = xr.decode_cf(pair.to_dataset(name='field'))['field']
    return pair


class MOM6DSSIMScorer:
    """Score one native MOM6 level, retaining its horizontal index ordering."""

    def __init__(self, dimensions, shape):
        self.dimensions, self.shape = tuple(dimensions), tuple(shape)
        axes = mom6_horizontal_dimensions(self.dimensions)
        self.scorable = (axes is not None and len(self.shape) == 2
                         and min(self.shape) > 10)

    def score(self, reference, candidate, attrs=None):
        if not self.scorable:
            return float('nan')
        if np.shape(reference) != np.shape(candidate) or np.size(reference) != math_prod(self.shape):
            raise ValueError("DSSIM fields do not match the prepared MOM6 grid")
        pair = xr.DataArray(np.stack([reference, candidate]).reshape((2,) + self.shape),
                            dims=('collection',) + self.dimensions)
        pair = normalize_mom6_grid(decode_metric_fields(pair, attrs))
        return dssim_score(pair.isel(collection=0, drop=True), pair.isel(collection=1, drop=True))

    def metadata(self):
        return {'method': 'native_mom6', 'dimensions': list(self.dimensions),
                'shape': list(self.shape), 'scorable': bool(self.scorable)}


def cached_ncol_scorer(key, latitude, longitude, **steps):
    """Reuse geometry across separate batch tasks in a worker; retain two grids."""
    scorer = _SCORERS.pop(key, None)
    if scorer is None:
        scorer = NcolDSSIMScorer(latitude, longitude, **steps)
    _SCORERS[key] = scorer
    while len(_SCORERS) > 2:
        _SCORERS.popitem(last=False)
    return scorer


def dssim_score(reference, candidate, data_type="cam-fv", weighted=False):
    """Use the existing higher-is-better ldcpy score on one lat/lon level."""
    if set(reference.dims) != {"lat", "lon"} or set(candidate.dims) != {"lat", "lon"}:
        raise ValueError("DSSIM requires one latitude/longitude level.")
    reference, candidate = xr.align(reference, candidate, join="exact")
    if min(reference.sizes["lat"], reference.sizes["lon"]) <= 10:
        raise ValueError("DSSIM needs more than ten cells on each axis for its cropped filter.")
    fields = []
    for field in (reference, candidate):
        field = field.transpose("lat", "lon")
        field = field.copy(data=np.ascontiguousarray(field.values, dtype=np.float64))
        if not np.isfinite(field.values).any():
            return float("nan")
        fields.append(field)
    calcs = ldcpy.Diffcalcs(*fields, data_type, None, weighted=weighted)
    return float(calcs.get_diff_calc("ssim_fp"))


class NcolDSSIMScorer:
    """Cache only grid geometry; compare every candidate against fresh data."""

    def __init__(self, latitude, longitude, latitude_step=None, longitude_step=None):
        latitude, longitude = np.asarray(latitude), np.asarray(longitude)
        if latitude.ndim != 1 or longitude.shape != latitude.shape:
            raise ValueError("Online DSSIM needs matching one-dimensional lat(ncol)/lon(ncol).")
        self.coords = {"lat": ("ncol", latitude.copy()), "lon": ("ncol", longitude.copy())}
        template = xr.DataArray(np.zeros(len(latitude)), dims="ncol", coords=self.coords)
        lat, lon = source_coordinates(template)
        self.prepared = prepare_linear_regrid(lat, lon, latitude_step, longitude_step)
        if min(self.prepared["target_shape"]) <= 10:
            raise ValueError("Online DSSIM target needs more than ten cells on each axis.")
        self.latitude_step, self.longitude_step = latitude_step, longitude_step

    def score(self, reference, candidate, attrs=None):
        if np.size(reference) != len(self.coords["lat"][1]) or np.shape(reference) != np.shape(candidate):
            raise ValueError("DSSIM fields do not match the prepared source grid.")
        pair = xr.DataArray(np.stack([np.ravel(reference), np.ravel(candidate)]),
                            dims=("collection", "ncol"), coords=self.coords)
        # Offline xarray reads decode CF masking/scaling on the saved values.
        # Match that interpretation without modifying the arrays being written.
        decoding = {key: value for key, value in (attrs or {}).items()
                    if key in ('_FillValue', 'missing_value', 'scale_factor', 'add_offset', '_Unsigned')}
        if decoding:
            pair.attrs.update(decoding)
            pair = xr.decode_cf(pair.to_dataset(name='field'))['field']
        pair = interpolate_ncol_linear(pair, self.latitude_step, self.longitude_step,
                                       prepared=self.prepared)
        return dssim_score(pair.isel(collection=0, drop=True), pair.isel(collection=1, drop=True))

    def metadata(self):
        grid = self.prepared["grid"]
        return {"method": "linear", "nlat": len(grid["lat"]), "nlon": len(grid["lon"]),
                "latitude_step": grid["latitude_step"], "longitude_step": grid["longitude_step"],
                "unmapped_target_points": int(np.count_nonzero(~self.prepared["valid"]))}
