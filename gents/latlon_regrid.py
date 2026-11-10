"""Triangular linear remapping onto a coordinate-derived latitude-longitude grid.

Delaunay barycentric weights are built once and shared by every collection and
level. Longitude wrapping handles global grids and regional date-line crossings.
"""

import numpy as np
import xarray as xr
from scipy.spatial import Delaunay, QhullError, cKDTree


def _xyz(latitude, longitude):
    phi, theta = np.deg2rad(latitude), np.deg2rad(longitude)
    return np.column_stack((np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)))


def source_coordinates(da):
    for name in ("lat", "lon"):
        if name not in da.coords or da[name].dims != ("ncol",):
            raise ValueError(f"Linear regridding requires {name}(ncol) coordinates.")
    lat, lon = np.asarray(da.lat.values, dtype=float), np.asarray(da.lon.values, dtype=float)
    if len(lat) < 3 or not np.all(np.isfinite(lat)) or not np.all(np.isfinite(lon)):
        raise ValueError("Linear regridding requires at least three finite source coordinates.")
    if np.any(np.abs(lat) > 90):
        raise ValueError("Source latitudes must be in [-90, 90].")
    lon = np.mod(lon, 360.)
    if len(np.unique(np.column_stack((lat, lon)), axis=0)) != len(lat):
        raise ValueError("Linear regridding requires unique source lat-lon pairs.")
    return lat, lon


def infer_latlon_grid(lat, lon, latitude_step=None, longitude_step=None):
    """Infer angular resolution and extent without using tiny scattered-axis gaps.

    Rectangular inputs use median axis gaps. Other inputs use median nonzero
    spherical nearest-neighbor distance, interpreted as an equatorial angular
    spacing for both axes. Longitude coverage is the complement of a large empty
    arc, or the full globe when no such gap is present.
    """
    lat_values, lon_values = np.unique(lat), np.unique(lon)
    gaps = np.diff(np.r_[lon_values, lon_values[0] + 360])
    largest = int(np.argmax(gaps))
    rectangular = len(lat_values) * len(lon_values) == len(lat)
    if rectangular and len(lat_values) > 1 and len(lon_values) > 1:
        dlat = float(np.median(np.diff(lat_values)))
        # The largest gap is the empty arc for regional grids, rather than spacing.
        dlon = float(np.median(np.delete(gaps, largest)))
    else:
        xyz = _xyz(lat, lon)
        distance = cKDTree(xyz).query(xyz, k=min(8, len(lat)))[0][:, 1:]
        distance = np.where(distance > 1.e-10, distance, np.inf).min(axis=1)
        distance = distance[np.isfinite(distance)]
        if not len(distance):
            raise ValueError("Cannot infer spacing from coincident source points.")
        dlat = dlon = float(np.rad2deg(2 * np.arcsin(np.clip(np.median(distance) / 2, 0, 1))))
    desired_lat = dlat if latitude_step is None else float(latitude_step)
    desired_lon = dlon if longitude_step is None else float(longitude_step)
    if not np.isfinite(desired_lat) or not np.isfinite(desired_lon) or min(desired_lat, desired_lon) <= 0:
        raise ValueError("Latitude and longitude steps must be positive and finite.")

    global_lon = gaps[largest] <= 3 * dlon
    lon_start = 0. if global_lon else float(lon_values[(largest + 1) % len(lon_values)])
    lon_extent = 360. if global_lon else float(360. - gaps[largest])
    # Only a genuinely global source extends its target edges to the poles.
    global_lat = global_lon and lat_values[0] < -90 + 2 * dlat and lat_values[-1] > 90 - 2 * dlat
    lat_start, lat_end = (-90., 90.) if global_lat else (float(lat_values[0]), float(lat_values[-1]))
    lat_extent = lat_end - lat_start
    if min(lat_extent, lon_extent) <= 0:
        raise ValueError("Source coordinates must span both latitude and longitude.")
    nlat = max(1, round(lat_extent / desired_lat))
    nlon = max(1, round(lon_extent / desired_lon))
    if nlat * nlon > 5_000_000:
        raise ValueError("Inferred target exceeds five million cells; specify coarser grid steps.")
    lat_edges = np.linspace(lat_start, lat_end, nlat + 1)
    lon_edges = np.linspace(lon_start, lon_start + lon_extent, nlon + 1)
    # Do not extrapolate beyond the observed source latitude range at the poles.
    centers = (lat_edges[:-1] + lat_edges[1:]) / 2
    covered = np.flatnonzero((centers >= lat_values[0]) & (centers <= lat_values[-1]))
    if not len(covered):
        raise ValueError("No target latitudes fall within the source coverage.")
    lat_edges = lat_edges[covered[0]:covered[-1] + 2]
    return {
        "lat": (lat_edges[:-1] + lat_edges[1:]) / 2,
        "lon": (lon_edges[:-1] + lon_edges[1:]) / 2,
        "lat_edges": lat_edges, "lon_edges": lon_edges,
        "source_latitude_step": dlat, "source_longitude_step": dlon,
        "latitude_step": lat_extent / nlat, "longitude_step": lon_extent / nlon,
        "periodic": bool(global_lon), "longitude_origin": lon_start,
    }


def build_linear_weights(lat, lon, target_lat, target_lon, periodic=False, longitude_origin=0.):
    """Return three source indices and barycentric weights per target point."""
    source_lon = longitude_origin + (lon - longitude_origin) % 360
    points = np.column_stack((source_lon, lat))
    if periodic:
        points = np.concatenate((points - [360., 0.], points, points + [360., 0.]))
    try:
        triangulation = Delaunay(points)
    except QhullError as exc:
        raise ValueError("Source coordinates cannot form a 2D interpolation triangulation.") from exc
    target = np.column_stack((target_lon, target_lat))
    simplex = triangulation.find_simplex(target)
    valid = simplex >= 0
    indices = np.zeros((len(target), 3), dtype=int)
    weights = np.zeros((len(target), 3))
    transforms = triangulation.transform[simplex[valid]]
    first_two = np.einsum("ijk,ik->ij", transforms[:, :2], target[valid] - transforms[:, 2])
    weights[valid] = np.column_stack((first_two, 1 - first_two.sum(axis=1)))
    indices[valid] = triangulation.simplices[simplex[valid]] % len(lat)
    valid &= np.all(np.isfinite(weights), axis=1)
    # Numerical noise at triangle edges must not turn a zero-weight NaN into data loss.
    weights[np.abs(weights) < 1.e-12] = 0
    weights = np.clip(weights, 0, 1)
    weights = np.divide(weights, weights.sum(axis=1, keepdims=True),
                        out=np.zeros_like(weights), where=valid[:, None])
    weights[~valid] = 0
    return indices, weights, valid


def prepare_linear_regrid(lat, lon, latitude_step=None, longitude_step=None):
    """Prepare geometry once; field values and collection counts are independent."""
    grid = infer_latlon_grid(lat, lon, latitude_step, longitude_step)
    target_lon, target_lat = np.meshgrid(grid["lon"], grid["lat"])
    indices, weights, valid = build_linear_weights(lat, lon, target_lat.ravel(), target_lon.ravel(),
        periodic=grid["periodic"], longitude_origin=grid["longitude_origin"])
    if not np.any(valid):
        raise ValueError("No target points fall within the source interpolation domain.")
    return {"grid": grid, "target_shape": target_lat.shape, "indices": indices,
            "weights": weights, "valid": valid, "source_lat": lat.copy(), "source_lon": lon.copy(),
            "latitude_step": latitude_step, "longitude_step": longitude_step}


def interpolate_ncol_linear(da, latitude_step=None, longitude_step=None, *, prepared=None):
    lat, lon = source_coordinates(da)
    if prepared is None:
        prepared = prepare_linear_regrid(lat, lon, latitude_step, longitude_step)
    elif (not np.array_equal(lat, prepared["source_lat"]) or
          not np.array_equal(lon, prepared["source_lon"]) or
          latitude_step != prepared["latitude_step"] or longitude_step != prepared["longitude_step"]):
        raise ValueError("Prepared interpolation does not match source coordinates or target settings.")
    grid = prepared["grid"]
    indices, weights, valid = prepared["indices"], prepared["weights"], prepared["valid"]
    target_shape = prepared["target_shape"]
    working = da.transpose(*[dim for dim in da.dims if dim != "ncol"], "ncol")
    source = np.asarray(working.values).reshape(-1, len(lat))
    output = np.empty((len(source), len(valid)), dtype=np.result_type(source.dtype, np.float64))
    # A slice at a time bounds memory while all slices share identical weights.
    for i, values in enumerate(source):
        contributors = values[indices]
        output[i] = np.sum(np.where(weights > 0, contributors, 0) * weights, axis=1)
        output[i, ~valid] = np.nan
    coords = {name: coord for name, coord in working.coords.items() if "ncol" not in coord.dims}
    coords.update(lat=grid["lat"], lon=grid["lon"])
    result = xr.DataArray(output.reshape(working.shape[:-1] + target_shape),
        dims=working.dims[:-1] + ("lat", "lon"), coords=coords, attrs=dict(da.attrs), name=da.name)
    result.lat.attrs.update(standard_name="latitude", units="degrees_north", axis="Y")
    result.lon.attrs.update(standard_name="longitude", units="degrees_east", axis="X")
    area = np.diff(np.sin(np.deg2rad(grid["lat_edges"])))[:, None] * np.deg2rad(grid["longitude_step"])
    area = np.broadcast_to(area, target_shape).copy()
    result = result.assign_coords(cell_area=(("lat", "lon"), area))
    result.cell_area.attrs["units"] = "sr"
    result.attrs.update(cell_measures="area: cell_area", regrid_method="linear",
        latitude_step=grid["latitude_step"], longitude_step=grid["longitude_step"],
        inferred_source_latitude_step=grid["source_latitude_step"],
        inferred_source_longitude_step=grid["source_longitude_step"],
        unmapped_target_points=int(np.count_nonzero(~valid)))
    return result
