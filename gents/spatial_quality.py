"""Shared online/offline DSSIM calculation; imported only when scoring is needed."""

from collections import OrderedDict
import numpy as np
import xarray as xr
import ldcpy

from .latlon_regrid import (source_coordinates, prepare_linear_regrid,
                           interpolate_ncol_linear)

_SCORERS = OrderedDict()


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
