#!/usr/bin/env python
"""
OTIS.py
Written by Tyler Sutterley (12/2026)

Reads OTIS format tidal solutions provided by Oregon State University and ESR
    http://volkov.oce.orst.edu/tides/region.html
    https://www.esr.org/research/polar-tide-models/list-of-polar-tide-models/
    ftp://ftp.esr.org/pub/datasets/tmd/

PYTHON DEPENDENCIES:
    numpy: Scientific Computing Tools For Python
        https://numpy.org
        https://numpy.org/doc/stable/user/numpy-for-matlab-users.html
    pyproj: Python interface to PROJ library
        https://pypi.org/project/pyproj/
        https://pyproj4.github.io/pyproj/
    xarray: N-D labeled arrays and datasets in Python
        https://docs.xarray.dev/en/stable/

UPDATE HISTORY:
    Updated 12/2026: new lazy loaders for binary OTIS and ATLAS formats
        fixed overwriting of output multi-file elevations and transports
        use relocated subaccessor registration functions from io.utilities
        update _otis_coords to accept a node argument for staggered grids
        change crs attribute to be a WKT string instead of a dictionary
    Updated 11/2026: fix reading and merging ATLAS-compact transport files
    Updated 04/2026: compact subaccessor should be to dataset
        added lineage attributes to save model filename(s)
    Updated 02/2026: make dataset and datatree accessors for OTIS
        be subaccessors from dataset module
    Updated 01/2026: check if flexure variable exists in TMD3 files
    Updated 12/2025: no longer subclassing pathlib.Path for working directories
    Updated 11/2025: near-complete rewrite of program to use xarray
    Updated 10/2025: refactored binary read programs
        added option to use memory mapping for reading large files
    Updated 08/2025: use numpy degree to radian conversions
        added option to gap fill when reading constituent grids
    Updated 05/2025: added option to select constituents to read from model
    Updated 12/2024: released version of TMD3 has different variable names
    Updated 11/2024: expose buffer distance for cropping tide model data
    Updated 10/2024: save latitude and longitude to output constituent object
        fix error when using default bounds in extract_constants
    Updated 09/2024: using new JSON dictionary format for model projections
    Updated 08/2024: revert change and assume crop bounds are projected
    Updated 07/2024: added crop and bounds keywords for trimming model data
        convert the crs of bounds when cropping model data
    Updated 06/2024: change int32 to int to prevent overflows with numpy 2.0
    Updated 02/2024: don't overwrite hu and hv in _interpolate_zeta
        changed variable for setting global grid flag to is_global
    Updated 01/2024: construct currents masks differently if not global
        renamed currents masks and bathymetry interpolation functions
    Updated 12/2023: use new crs class for coordinate reprojection
    Updated 10/2023: fix transport variable entry for TMD3 models
    Updated 09/2023: prevent overwriting ATLAS compact x and y coordinates
    Updated 08/2023: changed ESR netCDF4 format to TMD3 format
    Updated 04/2023: using pathlib to define and expand tide model paths
    Updated 03/2023: add basic variable typing to function inputs
        new function name for converting coordinate reference systems
    Updated 12/2022: refactor tide read programs under io
        new functions to read and interpolate from constituents class
        refactored interpolation routines into new module
    Updated 11/2022: place some imports within try/except statements
        fix variable reads for ATLAS compact data formats
        use f-strings for formatting verbose or ascii output
    Updated 10/2022: invert current tide masks to be True for invalid points
    Updated 06/2022: unit updates in the ESR netCDF4 format
    Updated 05/2022: add functions for using ESR netCDF4 format models
        changed keyword arguments to camel case
    Updated 04/2022: updated docstrings to numpy documentation format
        use longcomplex data format to be windows compliant
    Updated 03/2022: invert tide mask to be True for invalid points
        add separate function for resampling ATLAS compact global model
        decode ATLAS compact constituents for Python3 compatibility
        reduce iterative steps when combining ATLAS local models
    Updated 02/2022: use ceiling of masks for interpolation
    Updated 07/2021: added checks that tide model files are accessible
    Updated 06/2021: fix tidal currents for bilinear interpolation
        check for nan points when reading elevation and transport files
    Updated 05/2021: added option for extrapolation cutoff in kilometers
    Updated 03/2021: add extrapolation check where there are no invalid points
        prevent ComplexWarning for fill values when calculating amplitudes
        can read from single constituent TPXO9 ATLAS binary files
        replaced numpy bool/int to prevent deprecation warnings
    Updated 02/2021: set invalid values to nan in extrapolation
        replaced numpy bool to prevent deprecation warning
    Updated 12/2020: added valid data extrapolation with nearest_extrap
    Updated 09/2020: set bounds error to false for regular grid interpolations
        adjust dimensions of input coordinates to be iterable
        use masked arrays with atlas models and grids. make 2' grid with nearest
    Updated 08/2020: check that interpolated points are within range of model
        replaced griddata interpolation with scipy regular grid interpolators
    Updated 07/2020: added function docstrings. separate bilinear interpolation
        update griddata interpolation. changed type variable to keyword argument
    Updated 06/2020: output currents as numpy masked arrays
        use argmin and argmax in bilinear interpolation
    Updated 11/2019: interpolate heights and fluxes to numpy masked arrays
    Updated 09/2019: output as numpy masked arrays instead of nan-filled arrays
    Updated 01/2019: decode constituents for Python3 compatibility
    Updated 08/2018: added option grid for using ATLAS outputs that
        combine both global and localized tidal solutions
        added multivariate spline interpolation option
    Updated 07/2018: added different interpolation methods
    Updated 09/2017: Adapted for Python
"""

from __future__ import division, annotations

import pyproj
import pathlib
import warnings
import functools
import numpy as np
import numpy.typing as npt
from typing import Literal
import xarray as xr
import pyTMD.utilities
from xarray.backends import BackendArray, BackendEntrypoint
from xarray.core import indexing
from .utilities import (
    combine_attrs,
    open_netcdf,
    lazy_map,
    lazy_variable,
    register_dataset_subaccessor,
    register_datatree_subaccessor,
    _bathymetry_mask,
    _combine_complex,
    _transport_to_current,
)

# attempt imports
dask = pyTMD.utilities.import_dependency("dask")
dask_available = pyTMD.utilities.dependency_available("dask")
# will need fsspec if reading from URLs
fsspec = pyTMD.utilities.import_dependency("fsspec")
fsspec_available = pyTMD.utilities.dependency_available("fsspec")

# suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)

__all__ = [
    "open_dataset",
    "open_mfdataset",
    "open_otis_dataset",
    "open_atlas_dataset",
    "open_tmd3_dataset",
    "open_otis_grid",
    "open_otis_elevation",
    "open_otis_transport",
    "open_atlas_grid",
    "open_atlas_elevation",
    "open_atlas_transport",
    "read_raw_binary",
    "write_raw_binary",
    "RangeReader",
    "OTISBackendEntrypoint",
    "ATLASBackendEntrypoint",
    "OTISDataset",
    "OTISDataTree",
    "CompactDataset",
]

# variable attributes
_attributes = dict(
    z=dict(
        bathymetry=dict(
            standard_name="ocean_depth",
            long_name="ocean depth",
            units="m",
        ),
        mask=dict(
            standard_name="sea_binary_mask",
            long_name="land-sea mask",
            units="1",
        ),
        elevation=dict(
            standard_name="tide_height",
            long_name="tidal_elevation",
            units="m",
        ),
    ),
    u=dict(
        bathymetry=dict(
            standard_name="ocean_depth",
            long_name="ocean depth at u-locations",
            units="m",
        ),
        mask=dict(
            standard_name="sea_binary_mask",
            long_name="land-sea mask at u-locations",
            units="1",
        ),
        current=dict(
            standard_name="eastward_tidal_current",
            long_name="zonal tidal currents on u-grid",
            units="m/s",
        ),
        transport=dict(
            standard_name="eastward_tidal_transport",
            long_name="zonal tidal transports on u-grid",
            units="m**2/s",
        ),
    ),
    v=dict(
        bathymetry=dict(
            standard_name="ocean_depth",
            long_name="ocean depth at v-locations",
            units="m",
        ),
        mask=dict(
            standard_name="sea_binary_mask",
            long_name="land-sea mask at v-locations",
            units="1",
        ),
        current=dict(
            standard_name="northward_tidal_current",
            long_name="meridional tidal currents on v-grid",
            units="m/s",
        ),
        transport=dict(
            standard_name="northward_tidal_transport",
            long_name="meridional tidal transports on v-grid",
            units="m**2/s",
        ),
    ),
)


# PURPOSE: read tide model files
def open_dataset(
    model_file: str | list | pathlib.Path,
    grid_file: str | pathlib.Path | None = None,
    format: str = "OTIS",
    **kwargs,
):
    """
    Open OTIS/ATLAS/TMD3 model files

    Parameters
    ----------
    model_file: str or pathlib.Path
        Input model file
    grid_file: str, pathlib.Path or None, default None
        Input model grid file
    format: str, default 'OTIS'
        Model format

            - ``'ATLAS'``
            - ``'OTIS'``
            - ``'TMD3'``
    group: str, default 'z'
        Tidal variable to read

            - ``'z'``: heights
            - ``'u'``: zonal currents
            - ``'U'``: zonal depth-averaged transport
            - ``'v'``: meridional currents
            - ``'V'``: meridional depth-averaged transport
    kwargs: dict
        Additional keyword arguments for opening files

    Returns
    -------
    ds: xarray.Dataset
        Tide model data
    """
    # set default keyword arguments
    kwargs.setdefault("group", "z")
    group = kwargs["group"].lower()
    # open file(s) as xarray dataset
    if format == "OTIS":
        # OTIS (single or multi-file)
        if grid_file is None:
            raise ValueError("OTIS models require a grid file")
        ds = open_otis_dataset(model_file, grid_file=grid_file, **kwargs)
    elif format == "ATLAS":
        # ATLAS-compact
        if grid_file is None:
            raise ValueError("ATLAS-compact models require a grid file")
        if isinstance(model_file, list):
            raise ValueError("ATLAS-compact models require a single file")
        ds = open_atlas_dataset(model_file, grid_file=grid_file, **kwargs)
    elif format == "TMD3":
        # TMD3 netCDF4
        if isinstance(model_file, list):
            raise ValueError("TMD3 models require a single file")
        ds = open_tmd3_dataset(model_file, **kwargs)
    # add attributes
    ds.attrs["format"] = format
    # convert transports to currents if necessary
    if kwargs["group"] in ("u", "v"):
        # convert transports to currents and update attributes
        for c in ds.tmd.constituents:
            ds[c] = lazy_map(
                _transport_to_current,
                ds[c],
                ds["bathymetry"],
                keep_attrs=True,
            )
            ds[c].attrs.update(_attributes[group]["current"])
    # return xarray dataset
    return ds


# PURPOSE: read a list of model files
def open_mfdataset(
    model_files: list[str] | list[pathlib.Path],
    group: str = "z",
    **kwargs,
):
    """
    Open multiple OTIS model files

    Parameters
    ----------
    model_files: list of str or pathlib.Path
        List of OTIS model files
    group: str, default 'z'
        Tidal variable to read

            - ``'z'``: heights
            - ``'u'``: zonal currents
            - ``'U'``: zonal depth-averaged transport
            - ``'v'``: meridional currents
            - ``'V'``: meridional depth-averaged transport
    parallel: bool, default False
        Open files in parallel using ``dask.delayed``
    kwargs: dict
        Additional keyword arguments for opening OTIS files

    Returns
    -------
    ds: xarray.Dataset
        OTIS tide model data
    """
    # set default keyword arguments
    kwargs.setdefault("parallel", False)
    parallel = kwargs.get("parallel") and dask_available
    # read each file as xarray dataset and append to list
    if (group == "z") and parallel:
        # elevations
        opener = dask.delayed(open_otis_elevation)
        (d,) = dask.compute([opener(f, **kwargs) for f in model_files])
    elif group == "z":
        # elevations
        d = [open_otis_elevation(f, **kwargs) for f in model_files]
    elif group in ("u", "U") and parallel:
        # transports are returned as (u,v)
        opener = dask.delayed(open_otis_transport)
        (d,) = dask.compute([opener(f, **kwargs)[0] for f in model_files])
    elif group in ("u", "U"):
        # transports are returned as (u,v)
        d = [open_otis_transport(f, **kwargs)[0] for f in model_files]
    elif group in ("v", "V") and parallel:
        # transports are returned as (u,v)
        opener = dask.delayed(open_otis_transport)
        (d,) = dask.compute([opener(f, **kwargs)[1] for f in model_files])
    elif group in ("v", "V"):
        # transports are returned as (u,v)
        d = [open_otis_transport(f, **kwargs)[1] for f in model_files]
    # merge datasets
    ds = xr.merge(d, combine_attrs=combine_attrs, compat="override")
    # add attributes
    ds.attrs["group"] = group.upper() if group in ("u", "v") else group
    # return xarray dataset
    return ds


def open_otis_dataset(
    model_file: str | list | pathlib.Path,
    grid_file: str | pathlib.Path,
    group: str = "z",
    **kwargs,
):
    """
    Open OTIS model files

    Parameters
    ----------
    model_file: str, list or pathlib.Path
        Input model file(s)
    grid_file: str, pathlib.Path
        Input model grid file
    group: str, default 'z'
        Tidal variable to read

            - ``'z'``: heights
            - ``'u'``: zonal currents
            - ``'U'``: zonal depth-averaged transport
            - ``'v'``: meridional currents
            - ``'V'``: meridional depth-averaged transport
    crs: int, str or dict, default 4326
        Coordinate reference system for the model data

    Returns
    -------
    ds: xarray.Dataset
        OTIS tide model data
    """
    # default coordinate reference system
    crs = kwargs.get("crs", 4326)
    # open grid file
    ds1 = open_otis_grid(grid_file, **kwargs)
    # add attributes
    ds1.attrs["crs"] = pyproj.CRS.from_user_input(crs).to_wkt()
    # open model file(s)
    if isinstance(model_file, list):
        # multi-file datasets
        ds2 = open_mfdataset(model_file, group=group, **kwargs)
    elif group == "z":
        # elevations
        ds2 = open_otis_elevation(model_file, **kwargs)
    elif group in ("u", "U"):
        # transports are returned as (u,v)
        ds2 = open_otis_transport(model_file, **kwargs)[0]
    elif group in ("v", "V"):
        # transports are returned as (u,v)
        ds2 = open_otis_transport(model_file, **kwargs)[1]
    # merge datasets
    ds = OTISDataset(ds1).merge(ds2, group=group)
    # add attributes
    ds.attrs["group"] = group.upper() if group in ("u", "v") else group
    # return xarray dataset
    return ds


def open_atlas_dataset(
    model_file: str | pathlib.Path,
    grid_file: str | pathlib.Path,
    group: str = "z",
    chunks: int | dict | str | None = None,
    combine: bool = True,
    eps: float = 1e-3,
    bounds: list | np.ndarray | None = None,
    **kwargs,
):
    """
    Open ATLAS model files

    Parameters
    ----------
    model_file: str or pathlib.Path
        Input model file
    grid_file: str, pathlib.Path
        Input model grid file
    group: str, default 'z'
        Tidal variable to read

            - ``'z'``: heights
            - ``'u'``: zonal currents
            - ``'U'``: zonal depth-averaged transport
            - ``'v'``: meridional currents
            - ``'V'``: meridional depth-averaged transport
    combine: bool, default True
        Combine the global and local solutions on the refined grid

        If ``False``, return the global solutions only
    crs: int, str or dict, default 4326
        Coordinate reference system for the model data
    chunks: int, dict, str, or None, default None
        Coerce output to specified chunks
    eps: float, default 1e-3
        Tolerance for placing local solutions within the refined global grid
    bounds: list, np.ndarray or None, default None
        Bounding box (``xmin``, ``xmax``, ``ymin``, ``ymax``) to read

        Only the global solution and the local solutions within the
        bounds are read and combined

        Combining the full model (without ``bounds``) reads all of the data
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when files are URLs

    Returns
    -------
    ds: xarray.Dataset
        ATLAS tide model data
    """
    # default coordinate reference system
    crs = kwargs.get("crs", 4326)
    # options for opening files
    storage_options = kwargs.get("storage_options")
    # open grid file
    ds1, dt1 = open_atlas_grid(grid_file, storage_options=storage_options)
    # open model file(s)
    if group == "z":
        # elevations are returned as (z, localz)
        ds2, dt2 = open_atlas_elevation(
            model_file, storage_options=storage_options
        )
    elif group in ("u", "U"):
        # transports are returned as (u, v, localu, localv)
        ds2, _, dt2, _ = open_atlas_transport(
            model_file, storage_options=storage_options
        )
    elif group in ("v", "V"):
        # transports are returned as (u, v, localu, localv)
        _, ds2, _, dt2 = open_atlas_transport(
            model_file, storage_options=storage_options
        )
    # combine local and global solutions
    if combine:
        # grid and model are on the same refined grid
        ds1 = CompactDataset(ds1).combine_local(
            dt1, chunks=chunks, eps=eps, bounds=bounds
        )
        ds2 = CompactDataset(ds2).combine_local(
            dt2, chunks=chunks, eps=eps, bounds=bounds
        )
        ds = xr.merge(
            [ds1, ds2], combine_attrs=combine_attrs, compat="override"
        )
    else:
        # treat as OTIS model and drop local solutions
        # interpolate global grid variables to u and v nodes
        ds = OTISDataset(ds1).merge(ds2, group=group)
        # coerce to specified chunks
        if chunks is not None:
            ds = ds.chunk(chunks)
    # add attributes
    ds.attrs["crs"] = pyproj.CRS.from_user_input(crs).to_wkt()
    ds.attrs["group"] = group.upper() if group in ("u", "v") else group
    # return xarray dataset
    return ds


# PURPOSE: read TMD3 netCDF4 files
def open_tmd3_dataset(
    input_file: str | pathlib.Path,
    group: str = "z",
    chunks: int | dict | str | None = None,
    **kwargs,
):
    """
    Open TMD3-formatted netCDF4 files

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input TMD3 netCDF4 file
    group: str, default 'z'
        Tidal variable to read

            - ``'z'``: heights
            - ``'u'``: zonal currents
            - ``'U'``: zonal depth-averaged transport
            - ``'v'``: meridional currents
            - ``'V'``: meridional depth-averaged transport
    chunks: int, dict, str, or None, default None
        Variable chunk sizes for dask (see ``xarray.open_dataset``)

    Returns
    -------
    ds: xarray.Dataset
        TMD3 tide model data
    """
    # read the netCDF4-format tide grid file
    tmp = open_netcdf(
        input_file,
        chunks=chunks,
        mask_and_scale=True,
    )
    # replace constituents array with names
    constituents = tmp.constituents.attrs["constituent_order"].split()
    tmp["constituents"] = constituents
    # coordinate reference system
    spatial_proj4 = tmp.mapping.attrs.get("spatial_proj4", 4326)
    # flip y orientation to be monotonically increasing
    tmp = tmp.reindex(y=tmp.y[::-1])
    # mapping for real and imaginary components
    mapping_real = dict(z="hRe", u="URe", v="VRe")
    mapping_imag = dict(z="hIm", u="UIm", v="VIm")
    # get units attributes for model group
    real_key = mapping_real[group.lower()]
    imag_key = mapping_imag[group.lower()]
    units = tmp[real_key].attrs.get("units")
    # combine real and imaginary components
    # convert imaginary component to negative to match convention
    # lazily-indexed data are only read and converted when accessed
    darr = lazy_map(_combine_complex, tmp[real_key], tmp[imag_key], sign=-1)
    ds = darr.to_dataset(dim="constituents")
    # read water column thickness, mask and flexure
    ds["mask"] = tmp["mask"]
    # convert bathymetry to float and rename to match
    ds["bathymetry"] = lazy_map(np.asarray, tmp.wct, dtype="f", keep_attrs=True)
    # convert flexure from percent to scale factor
    if hasattr(tmp, "flexure"):
        scale = functools.partial(np.multiply, 1.0 / 100.0, dtype="f")
        ds["flexure"] = lazy_map(scale, tmp.flexure, keep_attrs=True)
        ds["flexure"].attrs["standard_name"] = "ice_flexure_fraction"
    # add attributes
    for con in ds.data_vars:
        ds[con].attrs["units"] = units
    ds.attrs["crs"] = pyproj.CRS.from_user_input(spatial_proj4).to_wkt()
    ds.attrs["group"] = group.upper() if group in ("u", "v") else group
    ds.attrs["lineage"] = pathlib.Path(input_file).name
    # return xarray dataset
    return ds


# PURPOSE: read OTIS grid files
def open_otis_grid(
    input_file: str | pathlib.Path,
    chunks: int | dict | str | None = None,
    **kwargs,
):
    """
    Open OTIS model grid files

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input OTIS grid file
    chunks: int, dict, str, or None, default None
        Coerce output to specified chunks
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when ``input_file`` is a URL

    Returns
    -------
    ds: xarray.Dataset
        OTIS grid data
    """
    reader = _open_reader(input_file, **kwargs)
    ds, _ = _otis_grid(reader)
    # coerce to specified chunks
    if chunks is not None:
        ds = ds.chunk(chunks)
    # return xarray dataset
    return ds


# PURPOSE: read OTIS elevation files
def open_otis_elevation(
    input_file: str | pathlib.Path,
    chunks: int | dict | str | None = None,
    auto_complex: bool = True,
    **kwargs,
):
    """
    Read OTIS tidal elevation files

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input OTIS elevation file
    chunks: int, dict, str, or None, default None
        Coerce output to specified chunks
    auto_complex: bool, default True
        Return constituents as complex values

        If ``False``, return the stored real and imaginary components
        along a trailing ``ri`` dimension
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when ``input_file`` is a URL

    Returns
    -------
    ds: xarray.Dataset
        OTIS tidal elevation data
    """
    reader = _open_reader(input_file, **kwargs)
    ds, _ = _otis_elevation(reader, auto_complex=auto_complex)
    # coerce to specified chunks
    if chunks is not None:
        ds = ds.chunk(chunks)
    # return xarray dataset
    return ds


# PURPOSE: read OTIS transport files
def open_otis_transport(
    input_file: str | pathlib.Path,
    chunks: int | dict | str | None = None,
    auto_complex: bool = True,
    **kwargs,
):
    """
    Read OTIS tidal transport files

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input OTIS transport file
    chunks: int, dict, str, or None, default None
        Coerce output to specified chunks
    auto_complex: bool, default True
        Return constituents as complex values

        If ``False``, return the stored real and imaginary components
        along a trailing ``ri`` dimension
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when ``input_file`` is a URL

    Returns
    -------
    dsu: xarray.Dataset
        OTIS zonal tidal transport data
    dsv: xarray.Dataset
        OTIS meridional tidal transport data
    """
    reader = _open_reader(input_file, **kwargs)
    dsu, dsv, _ = _otis_transport(reader, auto_complex=auto_complex)
    # coerce to specified chunks
    if chunks is not None:
        dsu = dsu.chunk(chunks)
        dsv = dsv.chunk(chunks)
    # return xarray datasets
    return dsu, dsv


# PURPOSE: read ATLAS-compressed grid files
def open_atlas_grid(
    input_file: str | pathlib.Path,
    **kwargs,
):
    """
    Open ATLAS-compressed model grid files

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input ATLAS grid file
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when ``input_file`` is a URL

    Returns
    -------
    ds: xarray.Dataset
        ATLAS global grid data
    dtree: xarray.DataTree
        Local ATLAS grid solutions
    """
    reader = _open_reader(input_file, **kwargs)
    # read global grid
    ds, h = _otis_grid(reader, convert_longitudes=False)
    nx, ny = h["nx"], h["ny"]
    # local solution mask follows the land-sea mask
    offset = h["end"] + 8
    pmask = OTISRecordArray(reader, offset, ny, nx, ">i4")
    offset += 4 * nx * ny
    ds["local"] = lazy_variable(("y", "x"), pmask)
    # catalog and read local solutions
    offset += 8
    records = _index_grid_locals(reader, offset)
    dtree = _local_datatree(reader, records, "grid")
    # return xarray dataset (global) and datatree (local)
    return (ds, dtree)


# PURPOSE: read ATLAS-compressed elevation files
def open_atlas_elevation(
    input_file: str | pathlib.Path,
    auto_complex: bool = True,
    **kwargs,
):
    """
    Open ATLAS-compressed tidal elevation files

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input ATLAS elevation file
    auto_complex: bool, default True
        Return constituents as complex values

        If ``False``, return the stored real and imaginary components
        along a trailing ``ri`` dimension
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when ``input_file`` is a URL

    Returns
    -------
    ds: xarray.Dataset
        ATLAS global tidal elevation data
    dtree: xarray.DataTree
        Local ATLAS tidal elevation solutions
    """
    reader = _open_reader(input_file, **kwargs)
    # read global solution
    ds, h = _otis_elevation(reader, auto_complex=auto_complex)
    # catalog and read local solutions
    records = _index_elevation_locals(reader, h["end"])
    dtree = _local_datatree(reader, records, "z", auto_complex)
    # return xarray dataset (global) and datatree (local)
    return (ds, dtree)


# PURPOSE: read ATLAS-compressed transport files
def open_atlas_transport(
    input_file: str | pathlib.Path,
    auto_complex: bool = True,
    **kwargs,
):
    """
    Open ATLAS-compressed tidal transport files

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input ATLAS transport file
    auto_complex: bool, default True
        Return constituents as complex values

        If ``False``, return the stored real and imaginary components
        along a trailing ``ri`` dimension
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when ``input_file`` is a URL

    Returns
    -------
    dsu: xarray.Dataset
        ATLAS global zonal tidal transport data
    dsv: xarray.Dataset
        ATLAS global meridional tidal transport data
    dtu: xarray.DataTree
        Local ATLAS zonal tidal transport solutions
    dtv: xarray.DataTree
        Local ATLAS meridional tidal transport solutions
    """
    reader = _open_reader(input_file, **kwargs)
    # read global solutions
    dsu, dsv, h = _otis_transport(reader, auto_complex=auto_complex)
    # catalog and read local solutions
    records = _index_transport_locals(reader, h["end"])
    dtu = _local_datatree(reader, records, "u", auto_complex)
    dtv = _local_datatree(reader, records, "v", auto_complex)
    # return xarray datasets (global) and datatrees (local)
    return (dsu, dsv, dtu, dtv)


# PURPOSE: file reader for local paths and URLs
def _open_reader(
    input_file: str | pathlib.Path,
    storage_options: dict | None = None,
    **kwargs,
):
    """
    Check that a model file exists and create a ``RangeReader``

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input model file
    storage_options: dict or None, default None
        Options passed to ``fsspec`` when ``input_file`` is a URL
    kwargs: dict
        Other keyword arguments of the calling function (ignored)
    """
    # tilde-expand input file
    input_file = pyTMD.utilities.Path(input_file).resolve()
    if isinstance(input_file, pathlib.Path) and not input_file.exists():
        raise FileNotFoundError(f"File not found: {input_file}")
    return RangeReader(input_file, **(storage_options or {}))


class RangeReader:
    """
    Byte-range reads from a local file or a URL

    Local files are read directly

    URLs are read with ``fsspec``

    The file headers are read once and cached

    Parameters
    ----------
    path: str or pathlib.Path
        Path or URL of the file
    header_bytes: int, default 65536
        Number of bytes to read and cache from the start of the file
    **storage_options: dict
        Options passed to ``fsspec`` for URLs
    """

    def __init__(
        self,
        path: str | pathlib.Path,
        header_bytes: int = 65536,
        **storage_options,
    ):
        self.path = str(path)
        self.storage_options = storage_options
        if pyTMD.utilities.is_valid_url(self.path):
            if not fsspec_available:
                msg = "fsspec is required for reading from URLs"
                raise ImportError(msg)
            # build fsspec filesystem and file path
            self._fs, self._fpath = fsspec.core.url_to_fs(
                self.path, **storage_options
            )
            self.size = self._fs.size(self._fpath)
        else:
            self._fs, self._fpath = None, self.path
            self.size = pathlib.Path(self.path).stat().st_size
        # try to read just the header bytes
        self._head = self.read(0, min(header_bytes, self.size))

    @property
    def name(self) -> str:
        """Base name of the file"""
        return pyTMD.utilities.Path(self.path).name

    def read(self, offset: int, nbytes: int) -> bytes:
        """Read ``nbytes`` starting at ``offset``"""
        if self._fs is not None:
            # extract bytes from remote file using fsspec
            return self._fs.cat_file(
                self._fpath, start=offset, end=offset + nbytes
            )
        else:
            # read range from local file
            with open(self._fpath, mode="rb") as fid:
                fid.seek(offset)
                return fid.read(nbytes)

    def array(self, offset: int, dtype: str | np.dtype, count: int):
        """Read ``count`` values of ``dtype`` starting at ``offset``"""
        # ensure dtype and count are valid
        dtype = np.dtype(dtype)
        count = int(count)
        # calculate number of bytes to read for array
        nbytes = dtype.itemsize * count
        # ensure offset and nbytes are integers
        offset, nbytes = int(offset), int(nbytes)
        # read from the cached header if possible
        if offset + nbytes <= len(self._head):
            buffer = self._head[offset : offset + nbytes]
        else:
            buffer = self.read(offset, nbytes)
        # convert the buffer to a numpy array of the requested dtype
        return np.frombuffer(buffer, dtype=dtype, count=count)

    # allow workers to reopen the file
    def __reduce__(self):
        return (_reopen, (type(self), self.path, self.storage_options))


def _reopen(cls, path, storage_options):
    return cls(path, **storage_options)


class OTISRecordArray(BackendArray):
    """
    Lazily read a global OTIS record stored as (ny, nx, nvar) values

    Each read covers the rows that are accessed as a single byte range

    Parameters
    ----------
    reader: RangeReader
        Reader for the file
    offset: int
        Byte offset of the record
    ny: int
        Number of rows
    nx: int
        Number of columns
    dtype: str or numpy.dtype
        Stored data type (``'>c8'`` for tidal constituents)
    nvar: int, default 1
        Number of variables per grid cell within the file
        (elevations=1, transports=2)
    index: int, default 0
        Index of the value to read in each grid cell
    auto_complex: bool, default True
        Combine real and imaginary components into complex values
    """

    def __init__(
        self,
        reader: RangeReader,
        offset: int,
        ny: int,
        nx: int,
        dtype: str | np.dtype,
        nvar: int = 1,
        index: int = 0,
        auto_complex: bool = True,
    ):
        self.reader = reader
        self.offset = int(offset)
        self.ny, self.nx = int(ny), int(nx)
        self.raw = np.dtype(dtype)
        self.nvar, self.index = int(nvar), int(index)
        self.is_complex = self.raw.kind == "c"
        self.auto_complex = auto_complex
        # split complex values into real and imaginary components
        self.stacked = self.is_complex and not auto_complex
        if self.stacked:
            # convert to stacked real and imaginary components
            self.shape = (self.ny, self.nx, 2)
            self.dtype = np.dtype("f4")
        else:
            # keep data as is (complex or original data type)
            # remap to machine (native) byte order
            self.shape = (self.ny, self.nx)
            self.dtype = self.raw.newbyteorder("native")

    def _rows(self, key):
        """Read the rows selected by ``key``"""
        if isinstance(key, slice):
            y0, y1, step = key.indices(self.ny)
        else:
            y0, step = int(key) % self.ny, 1
            y1 = y0 + 1
        # remap to machine (native) byte order
        native = self.raw.newbyteorder("native")
        if y1 <= y0:
            return np.empty((0, self.nx), dtype=native)
        nbytes = self.nx * self.nvar * self.raw.itemsize
        data = self.reader.array(
            self.offset + y0 * nbytes,
            self.raw,
            (y1 - y0) * self.nx * self.nvar,
        ).reshape(y1 - y0, self.nx, self.nvar)
        return data[::step, :, self.index].astype(native)

    def _getitem(self, key):
        data = self._rows(key[0])[:, key[1]]
        if self.is_complex:
            # mask invalid and zero values (land points)
            data[np.isnan(data) | (data == 0)] = np.nan + 0j
        if self.stacked:
            # stack real and imaginary components
            data = np.stack([data.real, data.imag], axis=-1)[..., key[2]]
        # drop the row dimension for integer indices
        return data if isinstance(key[0], slice) else data[0]

    def __getitem__(self, key):
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._getitem
        )


class ATLASLocalArray(BackendArray):
    """
    Lazily read a local ATLAS record of ``n`` values

    Parameters
    ----------
    reader: RangeReader
        Reader for the file
    offset: int
        Byte offset of the record
    n: int
        Number of values
    dtype: str or numpy.dtype
        Stored data type
    auto_complex: bool, default True
        Combine real and imaginary components into complex values
    """

    def __init__(
        self,
        reader: RangeReader,
        offset: int,
        n: int,
        dtype: str | np.dtype,
        auto_complex: bool = True,
    ):
        self.reader, self.offset, self.n = reader, int(offset), int(n)
        self.raw = np.dtype(dtype)
        self.auto_complex = auto_complex
        # split complex values into real and imaginary components
        self.stacked = (self.raw.kind == "c") and not auto_complex
        if self.stacked:
            # convert to stacked real and imaginary components
            self.shape = (self.n, 2)
            self.dtype = np.dtype("f4")
        else:
            # keep data as is (complex or original data type)
            # remap to machine (native) byte order
            self.shape = (self.n,)
            self.dtype = self.raw.newbyteorder("native")

    def _getitem(self, key):
        if isinstance(key[0], slice):
            i0, i1, step = key[0].indices(self.n)
        else:
            i0, step = int(key[0]) % self.n, 1
            i1 = i0 + 1
        # remap to machine (native) byte order
        native = self.raw.newbyteorder("native")
        data = self.reader.array(
            self.offset + i0 * self.raw.itemsize, self.raw, max(i1 - i0, 0)
        ).astype(native)[::step]
        if self.stacked:
            data = np.stack([data.real, data.imag], axis=-1)[:, key[1]]
        return data if isinstance(key[0], slice) else data[0]

    def __getitem__(self, key):
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._getitem
        )


class LocalCoordinateArray(BackendArray):
    """
    Lazily computed coordinates of local ATLAS solutions

    Parameters
    ----------
    reader: RangeReader
        Reader for the file
    offset: int
        Byte offset of the (1-based) indices
    n: int
        Number of values
    axis: numpy.ndarray
        Coordinates of the local grid
    shift: float, default 0.0
        Offset to add to the coordinates (staggered grids)
    """

    def __init__(
        self,
        reader: RangeReader,
        offset: int,
        n: int,
        axis: np.ndarray,
        shift: float = 0.0,
    ):
        self.reader, self.offset, self.n = reader, int(offset), int(n)
        self.axis, self.shift = np.asarray(axis), shift
        self.shape, self.dtype = (self.n,), np.dtype("f8")

    def _getitem(self, key):
        indices = self.reader.array(self.offset, ">i4", self.n) - 1
        return self.axis[indices[key[0]]] + self.shift

    def __getitem__(self, key):
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._getitem
        )


def _ri_variable():
    """Coordinate for the real and imaginary components"""
    attrs = dict(flag_values=[0, 1], flag_meanings="real imaginary")
    return xr.Variable("ri", np.array([0, 1], dtype="i1"), attrs=attrs)


# PURPOSE: OTIS headers and lazy global datasets
def _otis_coords(
    nx: int,
    ny: int,
    xlim: np.ndarray,
    ylim: np.ndarray,
    node: str = "z",
):
    """
    Coordinates and spacing of an OTIS grid

    Parameters
    ----------
    nx: int
        Number of grid points in the x-direction
    ny: int
        Number of grid points in the y-direction
    xlim: np.ndarray
        Limits of the x-coordinate (x_min, x_max)
    ylim: np.ndarray
        Limits of the y-coordinate (y_min, y_max)
    node: str, default 'z'
        Grid node of the coordinates (``'z'``, ``'u'``, or ``'v'``)

    Returns
    -------
    x: np.ndarray
        x-coordinates of the grid points
    y: np.ndarray
        y-coordinates of the grid points
    dx: float
        Spacing in the x-direction
    dy: float
        Spacing in the y-direction
    """
    dx = (xlim[1] - xlim[0]) / nx
    dy = (ylim[1] - ylim[0]) / ny
    # calculate coordinates based on the grid node type
    # x-coordinates for edges and centers of grid cells
    if node.lower() == "u":
        x = np.linspace(xlim[0], xlim[1] - dx, nx)
    else:
        x = np.linspace(xlim[0] + dx / 2.0, xlim[1] - dx / 2.0, nx)
    # y-coordinates for edges and centers of grid cells
    if node.lower() == "v":
        y = np.linspace(ylim[0], ylim[1] - dy, ny)
    else:
        y = np.linspace(ylim[0] + dy / 2.0, ylim[1] - dy / 2.0, ny)
    # return coordinates and spacing
    return x, y, dx, dy


def _otis_grid(reader: RangeReader, convert_longitudes: bool = True):
    """Read an OTIS grid header and create a lazy grid dataset"""
    # set initial offset (skip 4 bytes)
    offset = 4
    # get model dimensions (skipping 4 byte record marker)
    nx, ny = reader.array(offset, ">i4", 2).astype("i8")
    offset += 2 * 4
    # extract x and y limits (could be latitude and longitude)
    ylim = reader.array(offset, ">f4", 2).copy()
    offset += 2 * 4
    xlim = reader.array(offset, ">f4", 2).copy()
    offset += 2 * 4
    (dt,) = reader.array(offset, ">f4", 1)
    offset += 4
    # convert longitudinal limits (if x == longitude)
    if convert_longitudes and (xlim[0] < 0) & (xlim[1] < 0) & (dt > 0):
        xlim += 360.0
    # read open boundary conditions
    (nob,) = reader.array(offset, ">i4", 1).astype("i8")
    offset += 4
    # skip 8 bytes
    offset += 8
    if nob == 0:
        iob = []
        offset += 4
    else:
        iob = reader.array(offset, ">i4", 2 * nob).reshape(nob, 2)
        offset += 2 * 4 * nob
    # skip 8 bytes
    offset += 8
    # offset of bathymetry record
    hz = OTISRecordArray(reader, offset, ny, nx, ">f4")
    offset += 4 * nx * ny
    # skip 8 bytes
    offset += 8
    # offset of mask record (1: wet point, 0: dry point)
    mz = OTISRecordArray(reader, offset, ny, nx, ">i4")
    offset += 4 * nx * ny
    # lazily-indexed bathymetry and mask records
    hz = xr.DataArray(lazy_variable(("y", "x"), hz))
    mz = xr.DataArray(lazy_variable(("y", "x"), mz))
    # create lazy dataset
    x, y, _, _ = _otis_coords(nx, ny, xlim, ylim)
    ds = xr.Dataset(
        data_vars=dict(
            bathymetry=hz,
            mask=lazy_map(_bathymetry_mask, hz, mz),
        ),
        coords=dict(x=x, y=y),
    )
    # add attributes
    ds.attrs["dt"] = dt.copy()
    ds.attrs["iob"] = iob.copy()
    ds.attrs["bounds"] = np.array([*xlim, *ylim], dtype=">f4")
    ds.attrs["lineage"] = reader.name
    for field in ["mask", "bathymetry"]:
        ds[field].attrs.update(_attributes["z"][field])
    header = dict(nx=nx, ny=ny, end=offset)
    return ds, header


def _otis_header(reader: RangeReader, nvar: int):
    """Read an OTIS elevation (nvar=1) or transport (nvar=2) header"""
    offset = 0
    ll, nx, ny, nc = reader.array(offset, ">i4", 4).astype("i8")
    offset += 4 * 4
    ylim = reader.array(offset, ">f4", 2).copy()
    offset += 2 * 4
    xlim = reader.array(offset, ">f4", 2).copy()
    offset += 2 * 4
    names = reader.array(offset, "|S4", nc)
    offset += 4 * int(nc)
    # offsets of each constituent record
    records = {}
    for c in names:
        # skip record markers
        offset += 8
        name = c.decode("utf8").rstrip()
        records[name] = offset
        # skip to next constituent
        offset += 8 * nvar * nx * ny
    return dict(nx=nx, ny=ny, xlim=xlim, ylim=ylim, records=records, end=offset)


def _complex_variables(reader, header, nvar, index, auto_complex):
    """Lazy complex variables for each constituent"""
    dims = ("y", "x") if auto_complex else ("y", "x", "ri")
    variables = {}
    for field, offset in header["records"].items():
        array = OTISRecordArray(
            reader,
            offset,
            header["ny"],
            header["nx"],
            ">c8",
            nvar=nvar,
            index=index,
            auto_complex=auto_complex,
        )
        variables[field] = lazy_variable(dims, array)
    return variables


def _otis_elevation(reader: RangeReader, auto_complex: bool = True):
    """Read an OTIS elevation header and create a lazy dataset"""
    h = _otis_header(reader, nvar=1)
    x, y, _, _ = _otis_coords(h["nx"], h["ny"], h["xlim"], h["ylim"])
    variables = _complex_variables(reader, h, 1, 0, auto_complex)
    ds = xr.Dataset(data_vars=variables, coords=dict(x=x, y=y))
    # add attributes
    ds.attrs["bounds"] = np.array([*h["xlim"], *h["ylim"]], dtype=">f4")
    ds.attrs["lineage"] = reader.name
    # add attributes for the real and imaginary parts if not auto_complex
    if not auto_complex:
        ds.coords["ri"] = _ri_variable()
    for field in ds.data_vars:
        ds[field].attrs.update(_attributes["z"]["elevation"])
    return ds, h


def _otis_transport(reader: RangeReader, auto_complex: bool = True):
    """Read an OTIS transport header and create lazy datasets"""
    h = _otis_header(reader, nvar=2)
    # Arakawa-C grid coordinates for transports
    xu, y, _, _ = _otis_coords(h["nx"], h["ny"], h["xlim"], h["ylim"], node="u")
    x, yv, _, _ = _otis_coords(h["nx"], h["ny"], h["xlim"], h["ylim"], node="v")
    # zonal transports are on u-grid and meridional on v-grid
    U = _complex_variables(reader, h, 2, 0, auto_complex)
    V = _complex_variables(reader, h, 2, 1, auto_complex)
    dsu = xr.Dataset(data_vars=U, coords=dict(x=xu, y=y))
    dsv = xr.Dataset(data_vars=V, coords=dict(x=x, y=yv))
    # add attributes
    for ds, group in [(dsu, "u"), (dsv, "v")]:
        ds.attrs["bounds"] = np.array([*h["xlim"], *h["ylim"]], dtype=">f4")
        ds.attrs["lineage"] = reader.name
        # add attributes for the real and imaginary parts if not auto_complex
        if not auto_complex:
            ds.coords["ri"] = _ri_variable()
        for field in ds.data_vars:
            ds[field].attrs.update(_attributes[group]["transport"])
    return dsu, dsv, h


# PURPOSE: catalog local ATLAS solutions from their headers
def _local_header(reader, offset, nint):
    """Read the dimensions, limits and constituents of a local solution"""
    dims = reader.array(offset, ">i4", nint).astype("i8")
    if np.any(dims <= 0):
        raise ValueError(f"Invalid local solution header at {offset}")
    offset += 4 * nint
    ylim = reader.array(offset, ">f4", 2).astype(">f8")
    offset += 8
    xlim = reader.array(offset, ">f4", 2).astype(">f8")
    offset += 8
    return dims, xlim, ylim, offset


def _local_name(reader, offset):
    """Read the name of a local solution"""
    name = b"".join(reader.array(offset, "|S4", 5))
    offset += 5 * 4
    return name.decode("utf8").strip(), offset


def _index_grid_locals(reader, offset):
    """Catalog local ATLAS grid solutions"""
    records = {}
    while offset < reader.size:
        # get dimensions, x/y limits, and offsets for local solution
        DIMS, XLIM, YLIM, offset = _local_header(reader, offset, 3)
        # extract dimensions
        NX, NY, ND = DIMS
        # get local solution name
        name, offset = _local_name(reader, offset)
        # skip 8 bytes
        offset += 8
        # build local record
        records[name] = dict(
            NX=NX,
            NY=NY,
            n=ND,
            xlim=XLIM,
            ylim=YLIM,
            ix=offset,
            iy=offset + 4 * ND,
        )
        # offset for next local solution
        offset += 8 * ND + 8
        # get bathymetry data of local solution
        records[name]["depth"] = offset
        offset += 4 * ND + 8
    return records


def _index_elevation_locals(reader, offset):
    """Catalog local ATLAS elevation solutions"""
    records = {}
    offset += 4
    while offset < reader.size:
        offset += 4
        # get dimensions, x/y limits, and offsets for local solution
        DIMS, XLIM, YLIM, offset = _local_header(reader, offset, 4)
        # extract dimensions
        NX, NY, NC, NZ = DIMS
        # get constituent names
        names = reader.array(offset, "|S4", NC)
        offset += 4 * NC
        # get local solution name
        name, offset = _local_name(reader, offset)
        # skip 8 bytes
        offset += 8
        # build local record
        rec = dict(
            NX=NX,
            NY=NY,
            n=NZ,
            xlim=XLIM,
            ylim=YLIM,
            ix=offset,
            iy=offset + 4 * NZ,
            records={},
        )
        # offset for next local solution
        offset += 8 * NZ + 4
        # get elevation data of local solution for each constituent
        for c in names:
            offset += 4
            rec["records"][c.decode("utf8").rstrip()] = offset
            offset += 8 * NZ + 4
        records[name] = rec
    return records


def _index_transport_locals(reader, offset):
    """Catalog local ATLAS transport solutions"""
    records = {}
    offset += 4
    while offset < reader.size:
        offset += 4
        # get dimensions, x/y limits, and offsets for local solution
        DIMS, XLIM, YLIM, offset = _local_header(reader, offset, 5)
        # extract dimensions
        NX, NY, NC, NU, NV = DIMS
        # get constituent names
        names = reader.array(offset, "|S4", NC)
        offset += 4 * NC
        # get local solution name
        name, offset = _local_name(reader, offset)
        offset += 8
        # build local record
        rec = dict(
            NX=NX,
            NY=NY,
            nu=NU,
            nv=NV,
            xlim=XLIM,
            ylim=YLIM,
            iux=offset,
            iuy=offset + 4 * NU,
        )
        offset += 8 * NU + 8
        rec.update(ivx=offset, ivy=offset + 4 * NV, records={})
        offset += 8 * NV + 4
        # get transport data of local solution for each constituent
        for c in names:
            offset += 4
            u = offset
            offset += 8 * NU + 8
            v = offset
            offset += 8 * NV + 4
            rec["records"][c.decode("utf8").rstrip()] = (u, v)
        records[name] = rec
    return records


def _local_datatree(reader, records, group, auto_complex=True):
    """Create a lazy DataTree of local ATLAS solutions"""
    dtree = xr.DataTree()
    for name, rec in records.items():
        NX, NY = rec["NX"], rec["NY"]
        X, Y, DX, DY = _otis_coords(NX, NY, rec["xlim"], rec["ylim"])
        # valid points and coordinates (u and v are staggered)
        if group in ("grid", "z"):
            n, ix, iy, sx, sy = rec["n"], rec["ix"], rec["iy"], 0.0, 0.0
        elif group == "u":
            n, ix, iy = rec["nu"], rec["iux"], rec["iuy"]
            sx, sy = -DX / 2.0, 0.0
        else:
            n, ix, iy = rec["nv"], rec["ivx"], rec["ivy"]
            sx, sy = 0.0, -DY / 2.0
        variables = dict(
            y=lazy_variable("i", LocalCoordinateArray(reader, iy, n, Y, sy)),
            x=lazy_variable("i", LocalCoordinateArray(reader, ix, n, X, sx)),
        )
        if group == "grid":
            depth = ATLASLocalArray(reader, rec["depth"], n, ">f4")
            variables["bathymetry"] = lazy_variable("i", depth)
        else:
            dims = "i" if auto_complex else ("i", "ri")
            for field, offset in rec["records"].items():
                if group == "u":
                    offset = offset[0]
                elif group == "v":
                    offset = offset[1]
                array = ATLASLocalArray(
                    reader, offset, n, ">c8", auto_complex=auto_complex
                )
                variables[field] = lazy_variable(dims, array)
        dtree[name] = xr.Dataset(variables)
        bounds = np.array([*rec["xlim"], *rec["ylim"]], dtype=">f4")
        dtree[name].attrs["bounds"] = bounds
        dtree[name].attrs["lineage"] = reader.name
    return dtree


# PURPOSE: read a variable from a raw binary file
# with the option to use memory-mapping
def read_raw_binary(
    path: str | pathlib.Path,
    dtype: np.dtype | str,
    shape: tuple,
    use_mmap: bool = False,
    offset: int = 0,
    order: Literal["C", "F"] = "C",
    **kwargs,
):
    """
    Read a variable from a raw binary file

    Parameters
    ----------
    path: str or pathlib.Path
        Path to input file
    dtype: numpy.dtype or str
        Variable data type
    shape: tuple
        Shape of the data
    use_mmap: bool, default False
        Create a memory-map of the variable
    offset: int, default 0
        Offset to apply on read
    order: str, default 'C'
        Memory layout of array

    Returns
    -------
    var: numpy.ndarray
        Data variable
    """
    # open the file and read the variable
    with open(path, mode="rb") as fid:
        if use_mmap:
            # use memory-mapping
            var = np.memmap(
                fid,
                dtype=np.dtype(dtype),
                mode="r",
                offset=offset,
                shape=shape,
                order=order,
            )
        else:
            # read variable directly
            count = np.prod(shape)
            var = np.fromfile(
                fid, dtype=np.dtype(dtype), offset=offset, count=count
            )
            var = var.reshape(shape, order=order)
    # return the variable
    return var


# PURPOSE: write a variable to a raw binary file with memory-mapping
def write_raw_binary(
    path: str | pathlib.Path,
    variable: npt.ArrayLike,
    offset: int = 0,
    order: Literal["C", "F"] = "C",
    **kwargs,
):
    """
    Write a variable to a raw binary file with memory-mapping

    Parameters
    ----------
    path: str or pathlib.Path
        Path to input file
    variable: numpy.ndarray, int or float
        Data variable to write
    offset: int, default 0
        Offset to apply on read
    order: str, default 'C'
        Memory layout of array
    kwargs: dict
        Additional keyword arguments for ``np.memmap``
    """
    # convert variable to array
    variable = np.array(variable)
    # set default keyword arguments
    kwargs.setdefault("shape", variable.shape)
    kwargs.setdefault("dtype", variable.dtype)
    # reshape variable
    variable = variable.reshape(kwargs["shape"], order=order)
    # use memory-mapping to write variable
    var = np.memmap(
        path,
        dtype=np.dtype(kwargs["dtype"]),
        mode="r+",
        offset=offset,
        shape=kwargs["shape"],
        order=order,
    )
    var[:] = variable.astype(kwargs["dtype"])
    var.flush()


# PURPOSE: OTIS utilities for xarray Datasets
@register_dataset_subaccessor("otis")
class OTISDataset:
    """``xarray.Dataset`` utilities for OTIS tidal models"""

    def __init__(self, ds):
        # initialize dataset
        self._ds = ds

    # PURPOSE: interpolate grid variables to u and v nodes
    def merge(self, ds, group: str = "z"):
        """
        Merge grid and model datasets while interpolating grid variables
        from zeta nodes to u and v nodes

        Parameters
        ----------
        ds: xarray.Dataset
            OTIS tide model data
        group: str, default 'z'
            Tidal variable of input dataset

                - ``'z'``: heights
                - ``'u'``: zonal currents
                - ``'U'``: zonal depth-averaged transport
                - ``'v'``: meridional currents
                - ``'V'``: meridional depth-averaged transport
        """
        # wrap mask if global
        mode = "wrap" if self.is_global else "edge"
        context = f"zeta_to_{group}"
        # interpolate to u and v nodes
        if group in ("u", "U"):
            # calculate Dataset on u grids
            # pad and roll the mask and bathymetry
            tmp = self._ds.pad(x=(1, 0), mode=mode).rolling(x=2)
            mask = tmp.min()["mask"].isel(x=slice(1, None))
            bathymetry = tmp.mean()["bathymetry"].isel(x=slice(1, None))
            # assign to dataset
            ds["mask"] = (ds.dims, mask.values)
            ds["bathymetry"] = ds["mask"] * bathymetry.values
            for field in ["mask", "bathymetry"]:
                ds[field].attrs.update(_attributes["u"][field])
            # update attributes
            ds.attrs = combine_attrs([self._ds.attrs, ds.attrs], context)
        elif group in ("v", "V"):
            # calculate Dataset on v grids
            # pad and roll the mask and bathymetry
            tmp = self._ds.pad(y=(1, 0), mode="edge").rolling(y=2)
            mask = tmp.min()["mask"].isel(y=slice(1, None))
            bathymetry = tmp.mean()["bathymetry"].isel(y=slice(1, None))
            # assign to dataset
            ds["mask"] = (ds.dims, mask.values)
            ds["bathymetry"] = ds["mask"] * bathymetry.values
            for field in ["mask", "bathymetry"]:
                ds[field].attrs.update(_attributes["v"][field])
            # update attributes
            ds.attrs = combine_attrs([self._ds.attrs, ds.attrs], context)
        else:
            # merge without interpolation
            ds = xr.merge(
                [self._ds, ds], combine_attrs=combine_attrs, compat="override"
            )
        # set coordinate reference system
        ds.attrs["crs"] = self.crs.to_wkt()
        # return the updated datasets
        return ds

    @property
    def crs(self):
        """Coordinate reference system of the ``Dataset``"""
        # return the CRS of the dataset
        # default is EPSG:4326 (WGS84)
        CRS = self._ds.attrs.get("crs", 4326)
        return pyproj.CRS.from_user_input(CRS)

    @property
    def is_global(self) -> bool:
        """Determine if the dataset covers a global domain"""
        # grid spacing in x-direction
        self._dx = self._ds.x[1] - self._ds.x[0]
        # check if global grid
        cyclic = np.isclose(self._ds.x[-1] - self._ds.x[0], 360.0 - self._dx)
        return self.crs.is_geographic and cyclic


def _header_limits(ds: xr.Dataset, node: str = "z") -> np.ndarray:
    """
    Grid limits of a dataset for OTIS headers

    Parameters
    ----------
    ds: xarray.Dataset
        OTIS dataset
    node: str, default 'z'
        Grid node of the coordinates

            - ``'z'``: cell centers
            - ``'u'``: western cell edges
            - ``'v'``: southern cell edges
    """
    x, y = ds["x"].values, ds["y"].values
    # if cannot calculate spacing: use stored bounds
    if (x.size < 2) or (y.size < 2):
        xmin, xmax, ymin, ymax = ds.attrs["bounds"]
        return np.array([ymin, ymax, xmin, xmax], dtype=">f4")
    # calculate grid spacing and limits
    dx, dy = x[1] - x[0], y[1] - y[0]
    # convert to cell edges for u and v nodes (Arakawa C-grid)
    x0 = x[0] if (node == "u") else x[0] - dx / 2.0
    y0 = y[0] if (node == "v") else y[0] - dy / 2.0
    # calculate grid limits
    xmin, xmax = [x0, x0 + x.size * dx]
    ymin, ymax = [y0, y0 + y.size * dy]
    return np.array([ymin, ymax, xmin, xmax], dtype=">f4")


# PURPOSE: OTIS utilities for xarray datatrees
@register_datatree_subaccessor("otis")
class OTISDataTree:
    """``xarray.DataTree`` utilities for OTIS tidal models"""

    def __init__(self, dtree):
        # initialize datatree
        self._dtree = dtree

    # PURPOSE: output grid file in OTIS format
    def to_grid(self, path: str | pathlib.Path):
        """
        Writes OTIS-format grid files

        Parameters
        ----------
        path: str or pathlib.Path
            Output OTIS grid file name
        """
        # tilde-expand output file
        path = pyTMD.utilities.Path(path).resolve()
        # verify output directory exists
        if isinstance(path, pathlib.Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        # verify output file exists
        path.touch()
        # offset in output file
        offset = 0
        # get c-grid data from elevation dataset
        ds = self._dtree["z"].to_dataset()
        # get dimensions
        nob = len(ds.attrs["iob"])
        ny = len(ds["y"])
        nx = len(ds["x"])
        # record length
        record_length = 32
        # write header to file
        header = np.array([record_length, nx, ny], dtype=">i4")
        write_raw_binary(path, header, shape=(3,), dtype=">i4", offset=offset)
        offset += 4 * 3
        # extract bounds and write to file
        write_raw_binary(
            path, _header_limits(ds), shape=(4,), dtype=">f4", offset=offset
        )
        offset += 4 * 4
        # extract time step and write to file
        write_raw_binary(
            path, ds.attrs["dt"], shape=(1,), dtype=">f4", offset=offset
        )
        offset += 4
        # write number of open boundaries to file
        write_raw_binary(path, nob, shape=(1,), dtype=">i4", offset=offset)
        offset += 4
        offset += 8
        if nob == 0:
            offset += 4
        else:
            write_raw_binary(
                path,
                ds.attrs["iob"],
                shape=(nob, 2),
                dtype=">i4",
                offset=offset,
            )
            offset += 4 * 2 * nob
        # write depth to file
        offset += 8
        write_raw_binary(
            path, ds["bathymetry"].to_numpy(), dtype=">f4", offset=offset
        )
        offset += 4 * nx * ny
        offset += 4
        # write mask to file
        offset += 4
        write_raw_binary(
            path, ds["mask"].to_numpy(), dtype=">i4", offset=offset
        )
        offset += 4 * nx * ny
        # end variable
        write_raw_binary(
            path, record_length, shape=(1,), dtype=">i4", offset=offset
        )
        offset += 4

    # PURPOSE: output elevation file in OTIS format
    def to_elevation(self, path: str | pathlib.Path, **kwargs):
        """
        Writes OTIS-format elevation files

        Parameters
        ----------
        path: str or pathlib.Path
            Output OTIS elevation file name
        """
        # tilde-expand output file
        path = pyTMD.utilities.Path(path).resolve()
        # verify output directory exists
        if isinstance(path, pathlib.Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        # verify output file exists
        path.touch()
        # offset in output file
        offset = 0
        # get z data
        ds = kwargs.get("z", self._dtree["z"].to_dataset())
        # get dimensions
        ny = len(ds["y"])
        nx = len(ds["x"])
        nc = len(ds.tmd.constituents)
        # length of header: allow for 4 character >i c_id strings
        header_length = 4 * (7 + nc)
        # write header to file
        header = np.array([header_length, nx, ny, nc], dtype=">i4")
        write_raw_binary(path, header, shape=(4,), dtype=">i4", offset=offset)
        offset += 4 * 4
        # extract bounds and write to file
        write_raw_binary(
            path, _header_limits(ds), shape=(4,), dtype=">f4", offset=offset
        )
        offset += 4 * 4
        # write constituent names to file
        write_raw_binary(
            path, ds.tmd.constituents, shape=(nc,), dtype="|S4", offset=offset
        )
        offset += 4 * nc
        offset += 4
        # write each constituent to file
        for c in ds.tmd.constituents:
            offset += 4
            # merge real and imaginary components of elevation
            temp = np.zeros((ny, nx, 2), dtype=">f4")
            temp[:, :, 0] = ds[c].real.values
            temp[:, :, 1] = ds[c].imag.values
            write_raw_binary(path, temp, dtype=">f4", offset=offset)
            offset += 4 * 2 * nx * ny
            offset += 4
        # end variable
        write_raw_binary(
            path, header_length, shape=(1,), dtype=">i4", offset=offset
        )
        offset += 4

    # PURPOSE: output transport file in OTIS format
    def to_transport(self, path: str | pathlib.Path, **kwargs):
        """
        Writes OTIS-format transport files

        Parameters
        ----------
        path: str or pathlib.Path
            Output OTIS elevation file name
        """
        # tilde-expand output file
        path = pyTMD.utilities.Path(path).resolve()
        # verify output directory exists
        if isinstance(path, pathlib.Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        # verify output file exists
        path.touch()
        # offset in output file
        offset = 0
        # get u and v data
        dsu = kwargs.get("u", self._dtree["u"].to_dataset())
        dsv = kwargs.get("v", self._dtree["v"].to_dataset())
        # get dimensions
        ny = len(dsu["y"])
        nx = len(dsu["x"])
        nc = len(dsu.tmd.constituents)
        # length of header: allow for 4 character >i c_id strings
        header_length = 4 * (7 + nc)
        # write header to file
        header = np.array([header_length, nx, ny, nc], dtype=">i4")
        write_raw_binary(path, header, shape=(4,), dtype=">i4", offset=offset)
        offset += 4 * 4
        # extract bounds and write to file
        write_raw_binary(
            path,
            _header_limits(dsu, node="u"),
            shape=(4,),
            dtype=">f4",
            offset=offset,
        )
        offset += 4 * 4
        # write constituent names to file
        write_raw_binary(
            path, dsu.tmd.constituents, shape=(nc,), dtype="|S4", offset=offset
        )
        offset += 4 * nc
        offset += 4
        # write each constituent to file
        for c in dsu.tmd.constituents:
            offset += 4
            # merge real and imaginary components of u and v transports
            temp = np.zeros((ny, nx, 4), dtype=">f4")
            temp[:, :, 0] = dsu[c].real.values
            temp[:, :, 1] = dsu[c].imag.values
            temp[:, :, 2] = dsv[c].real.values
            temp[:, :, 3] = dsv[c].imag.values
            write_raw_binary(path, temp, dtype=">f4", offset=offset)
            offset += 4 * 4 * nx * ny
            offset += 4
        # end variable
        write_raw_binary(
            path, header_length, shape=(1,), dtype=">i4", offset=offset
        )
        offset += 4

    # PURPOSE: output elevation file in OTIS format
    def to_mfelevation(self, directory: str | pathlib.Path):
        """
        Writes OTIS-format singular elevation files

        Parameters
        ----------
        directory: str or pathlib.Path
            Output directory for OTIS elevation files
        """
        # tilde-expand output directory
        directory = pyTMD.utilities.Path(directory).resolve()
        # verify output directory exists
        if isinstance(directory, pathlib.Path):
            directory.mkdir(parents=True, exist_ok=True)
        # get z data
        ds = self._dtree["z"].to_dataset()
        # write each constituent to file
        for c in ds.tmd.constituents:
            path = directory.joinpath(f"h_{c}")
            self.to_elevation(path, z=ds[[c]])

    # PURPOSE: output elevation file in OTIS format
    def to_mftransport(self, directory: str | pathlib.Path):
        """
        Writes OTIS-format singular transport files

        Parameters
        ----------
        directory: str or pathlib.Path
            Output directory for OTIS transport files
        """
        # tilde-expand output directory
        directory = pyTMD.utilities.Path(directory).resolve()
        # verify output directory exists
        if isinstance(directory, pathlib.Path):
            directory.mkdir(parents=True, exist_ok=True)
        # get u and v data
        dsu = self._dtree["u"].to_dataset()
        dsv = self._dtree["v"].to_dataset()
        # write each constituent to file
        for c in dsu.tmd.constituents:
            path = directory.joinpath(f"u_{c}")
            self.to_transport(path, u=dsu[[c]], v=dsv[[c]])


def _intersects(
    local: np.ndarray | list | None,
    bounds: np.ndarray | list | None,
    spacing: np.ndarray | list | tuple,
) -> bool:
    """
    Check if the bounds of a local solution intersect a bounding box

    Parameters
    ----------
    local: np.ndarray, list or None
        Bounding box of the local solution

        (``xmin``, ``xmax``, ``ymin``, ``ymax``)
    bounds: np.ndarray, list or None
        Bounding box of the global solution

        (``xmin``, ``xmax``, ``ymin``, ``ymax``)
    spacing: np.ndarray, list or tuple
        Grid spacing of the global solution

        (``dx``, ``dy``)
    """
    # verify bounding box and local bounds
    if (local is None) or (bounds is None):
        return True
    # extract from bounding box and local bounds
    xmin, xmax, ymin, ymax = np.asarray(bounds, dtype="f8")
    XMIN, XMAX, YMIN, YMAX = np.asarray(local, dtype="f8")
    # get spacing of global dataset
    dx, dy = np.asarray(spacing, dtype="f8")
    # check if the local solution intersects the bounding box
    if (YMAX < ymin - dy) or (YMIN > ymax + dy):
        return False
    # shift the local solution to compare longitude conventions
    return any(
        (XMAX + shift >= xmin - dx) and (XMIN + shift <= xmax + dx)
        for shift in (-360.0, 0.0, 360.0)
    )


# PURPOSE: ATLAS-compact utilities for xarray Datasets
@register_dataset_subaccessor("compact")
class CompactDataset:
    """
    ``xarray.Dataset`` utilities for ATLAS-compact tidal models
    """

    def __init__(self, ds, spacing: float | list[float] = 1.0 / 30.0):
        # initialize dataset
        self._ds = ds
        self._dx, self._dy = np.broadcast_to(np.atleast_1d(spacing), (2,))

    def window(self, bounds: list | np.ndarray | None = None):
        """
        Indices of the refined grid within a bounding box

        Parameters
        ----------
        bounds: list, np.ndarray or None, default None
            Bounding box (``xmin``, ``xmax``, ``ymin``, ``ymax``).
            Longitudes can be -180:180 or 0:360

            If ``None``, use the full refined grid

        Returns
        -------
        jx: np.ndarray
            Indices of the refined x-coordinates
        jy: np.ndarray
            Indices of the refined y-coordinates
        """
        jy, jx = (np.arange(n) for n in self.shape)
        if bounds is None:
            return jx, jy
        xmin, xmax, ymin, ymax = bounds
        # use all longitudes if the box crosses the 0:360 seam
        x0, width = np.mod(xmin, 360.0), xmax - xmin
        if (width < 360.0) and ((x0 + width) <= 360.0):
            valid = self._x >= x0 - self._dx
            valid &= self._x <= x0 + width + self._dx
            jx = np.flatnonzero(valid)
        valid = (self._y >= ymin - self._dy) & (self._y <= ymax + self._dy)
        jy = np.flatnonzero(valid)
        if (jx.size == 0) or (jy.size == 0):
            raise ValueError(f"Bounds {bounds} are outside of the model")
        return jx, jy

    def refine(self, bounds: list | np.ndarray | None = None):
        """
        Refine data resolution to a finer resolution

        Parameters
        ----------
        bounds: list, np.ndarray or None, default None
            Bounding box (``xmin``, ``xmax``, ``ymin``, ``ymax``)
            to refine

            If ``None``, refine the full grid
        """
        jx, jy = self.window(bounds)
        xi, yi = self._x[jx], self._y[jy]
        ds = self._ds
        # subset to the global cells needed for interpolation
        if bounds is not None:
            gx, gy = ds.x.values, ds.y.values
            ix = slice(
                max(np.searchsorted(gx, xi[0]) - 1, 0),
                np.searchsorted(gx, xi[-1]) + 1,
            )
            iy = slice(
                max(np.searchsorted(gy, yi[0]) - 1, 0),
                np.searchsorted(gy, yi[-1]) + 1,
            )
            ds = ds.isel(x=ix, y=iy)
        # create coordinate DataArrays
        x = xr.DataArray(xi, dims="x")
        y = xr.DataArray(yi, dims="y")
        # interpolate global model to refined grid
        ds = ds.interp(x=x, y=y)
        ds.attrs["bounds"] = np.array([xi[0], xi[-1], yi[0], yi[-1]])
        return ds

    def combine_local(
        self,
        dtree: xr.DataTree,
        chunks: int | dict | str | None = None,
        eps: float = 1e-3,
        bounds: list | np.ndarray | None = None,
    ):
        """Combine ATLAS model solutions into a single xarray Dataset

        Parameters
        ----------
        dtree: xarray.DataTree
            Local ATLAS model solutions
        chunks: int, dict, str, or None, default None
            Coerce output to specified chunks
        eps: float, default 1e-3
            Tolerance added to absorb the precision of local grid limits
        bounds: list, np.ndarray or None, default None
            Bounding box (``xmin``, ``xmax``, ``ymin``, ``ymax``) to
            combine

            Only local solutions within the bounds are read

            If ``None``, combine the full refined grid

        Returns
        -------
        ds: xarray.Dataset
            ATLAS tide model data
        """
        # create refined dataset
        ds = self.refine(bounds=bounds)
        ny, nx = ds.sizes["y"], ds.sizes["x"]
        # offsets of the refined dataset in the full refined grid
        x0, y0 = self._x[0], self._y[0]
        jx = np.round((ds.x.values[0] - x0) / self._dx).astype("i8")
        jy = np.round((ds.y.values[0] - y0) / self._dy).astype("i8")
        # get dataset spacing
        spacing = (self._dx, self._dy)
        # for each local model
        for region, local in dtree.children.items():
            # if supplying bounds:
            # skip local models outside of the provided bounds
            # (always True if bounds is None)
            if not _intersects(local.attrs.get("bounds"), bounds, spacing):
                continue
            # check if any model longitudes are -180:180
            X = local.x.values
            X = np.where(X >= 0, X, X + 360.0)
            # local indices in global model
            # (include tolerance for float32 precision of local grid limits)
            # (wrap longitudes that fall west of the first grid cell)
            indx = np.floor((X - x0) / self._dx + eps).astype("i8")
            indx = np.mod(indx, self.shape[1]) - jx
            indy = np.floor((local.y.values - y0) / self._dy + eps)
            indy = indy.astype("i8") - jy
            # reduce to indices within the refined dataset
            valid = (indx >= 0) & (indx < nx) & (indy >= 0) & (indy < ny)
            indx, indy = indx[valid], indy[valid]
            # for each data variable in the global model
            for key in ds.data_vars.keys():
                # check if data variable is in the local model
                if key in local.data_vars:
                    # replace global data with local data at valid indices
                    ds[key].data[indy, indx] = local[key].values[valid]
                elif key == "mask":
                    # replace global mask with local mask at valid indices
                    ds[key].data[indy, indx] = True
        # coerce to specified chunks
        if chunks is not None:
            ds = ds.chunk(chunks)
        # return combined xarray Dataset
        return ds

    @property
    def shape(self):
        """Grid dimensions"""
        nx = np.round(360.0 / self._dx).astype("i8")
        ny = np.round(180.0 / self._dy).astype("i8")
        return np.array([ny, nx])

    @property
    def size(self):
        """Grid size"""
        return np.prod(self.shape)

    @property
    def _x(self):
        """Refined x-coordinates"""
        return np.linspace(self.__xlim__[0], self.__xlim__[1], self.shape[1])

    @property
    def _y(self):
        """Refined y-coordinates"""
        return np.linspace(self.__ylim__[0], self.__ylim__[1], self.shape[0])

    @property
    def __xlim__(self):
        """Limits for x-coordinates"""
        return [self._dx / 2.0, 360.0 - self._dx / 2.0]

    @property
    def __ylim__(self):
        """Limits for y-coordinates"""
        return [-90.0 + self._dy / 2.0, 90.0 - self._dy / 2.0]

    @property
    def __bounds__(self):
        """Bounding box for refined grid"""
        return np.array([*self.__xlim__, *self.__ylim__])


# PURPOSE: file type from the OTIS and ATLAS naming convention
def _file_kind(input_file: str | pathlib.Path, kind: str | None = None):
    """
    Get the type of an OTIS or ATLAS-compact file from its name

    OTIS and ATLAS-compact files are named ``grid*`` (grid files),
    ``h*`` (elevation files) and ``u*`` (transport files)

    Parameters
    ----------
    input_file: str or pathlib.Path
        Input model file
    kind: str or None, default None
        File type (``'grid'``, ``'elevation'`` or ``'transport'``)
        if the file is not named by convention
    """
    if kind is not None:
        kind = kind.lower()
    else:
        name = pyTMD.utilities.Path(input_file).name.lower()
        if name.startswith("grid"):
            kind = "grid"
        elif name.startswith("h"):
            kind = "elevation"
        elif name.startswith("u"):
            kind = "transport"
        else:
            raise ValueError(
                f"Cannot get file type from {name!r}: set kind to "
                "'grid', 'elevation' or 'transport'"
            )
    if kind not in ("grid", "elevation", "transport"):
        raise ValueError(f"Unknown file type {kind!r}")
    return kind


def _transport_index(group: str | None):
    """
    Index of the requested transport in (u, v) pairs

    Parameters
    ----------
    group: str or None
        Transport to read (``'u'`` or ``'v'``).  Defaults to ``'u'``
    """
    if group in (None, "u", "U"):
        return 0
    elif group in ("v", "V"):
        return 1
    raise ValueError(f"Invalid group {group!r} for transport files")


class OTISBackendEntrypoint(BackendEntrypoint):
    """
    ``xarray`` backend for OTIS tide model files

    Parameters
    ----------
    auto_complex: bool, default True
        Return constituents as complex values

        If ``False``, return the stored real and imaginary components
        along a trailing ``ri`` dimension
    group: str or None, default None
        Transport to read (``'u'`` or ``'v'``) from transport files.
        Defaults to ``'u'``
    kind: str or None, default None
        File type (``'grid'``, ``'elevation'`` or ``'transport'``)
        if the file is not named by convention
    storage_options: dict or None, default None
        Options passed to ``fsspec`` for URLs
    """

    description = "Open OTIS binary tide model files"
    url = "https://www.tpxo.net/"
    open_dataset_parameters = (
        "filename_or_obj",
        "drop_variables",
        "auto_complex",
        "group",
        "kind",
        "storage_options",
    )

    def guess_can_open(self, filename_or_obj):
        # binary files without a signature: engine must be given
        return False

    def _open(self, path, auto_complex, kind, storage_options):
        # the file type is returned rather than stored on the instance:
        # xarray shares one backend instance between all open calls
        kind = _file_kind(path, kind)
        options = dict(storage_options=storage_options)
        if kind == "grid":
            ds = open_otis_grid(path, **options)
            datasets = (ds,)
        elif kind == "elevation":
            ds = open_otis_elevation(path, auto_complex=auto_complex, **options)
            datasets = (ds,)
        else:
            datasets = open_otis_transport(
                path, auto_complex=auto_complex, **options
            )
        return kind, datasets

    def open_dataset(
        self,
        filename_or_obj,
        *,
        drop_variables=None,
        auto_complex: bool = True,
        group: str | None = None,
        kind: str | None = None,
        storage_options: dict | None = None,
    ):
        kind, datasets = self._open(
            filename_or_obj, auto_complex, kind, storage_options
        )
        # get the requested dataset
        i = _transport_index(group) if kind == "transport" else 0
        ds = datasets[i]
        # return the dataset without any dropped variables
        return ds.drop_vars(drop_variables or [], errors="ignore")

    def open_datatree(
        self,
        filename_or_obj,
        *,
        drop_variables=None,
        auto_complex: bool = True,
        kind: str | None = None,
        storage_options: dict | None = None,
        **kwargs,
    ):
        kind, datasets = self._open(
            filename_or_obj, auto_complex, kind, storage_options
        )
        # drop any requested variables
        if drop_variables:
            datasets = [
                d.drop_vars(drop_variables, errors="ignore") for d in datasets
            ]
        # return the datatree with the requested datasets
        if kind == "transport":
            return xr.DataTree.from_dict(dict(u=datasets[0], v=datasets[1]))
        return xr.DataTree(datasets[0])


class ATLASBackendEntrypoint(BackendEntrypoint):
    """
    ``xarray`` backend for ATLAS-compact tide model files

    Parameters
    ----------
    auto_complex: bool, default True
        Return constituents as complex values

        If ``False``, return the stored real and imaginary components
        along a trailing ``ri`` dimension
    group: str or None, default None
        Transport to read (``'u'`` or ``'v'``) from transport files.
        Defaults to ``'u'``
    kind: str or None, default None
        File type (``'grid'``, ``'elevation'`` or ``'transport'``)
        if the file is not named by convention
    combine: bool, default True
        Combine the global and local solutions on the refined grid

        If ``False``, return the global solution only

        Combining the full model (without ``bounds``) reads all of the data
    bounds: list, np.ndarray or None, default None
        Combine the global and local solutions within a bounding box
        (``xmin``, ``xmax``, ``ymin``, ``ymax``)
    spacing: float, default 1/30
        Resolution of the combined solution
    eps: float, default 1e-3
        Tolerance for placing local solutions within the combined grid
    storage_options: dict or None, default None
        Options passed to ``fsspec`` for URLs
    """

    description = "Open ATLAS-compact tide model files"
    url = "https://www.tpxo.net/"
    open_dataset_parameters = (
        "filename_or_obj",
        "drop_variables",
        "auto_complex",
        "group",
        "kind",
        "combine",
        "bounds",
        "spacing",
        "eps",
        "storage_options",
    )

    def guess_can_open(self, filename_or_obj):
        # binary files without a signature: engine must be given
        return False

    def _open(self, path, auto_complex, kind, storage_options):
        # the file type is returned rather than stored on the instance:
        # xarray shares one backend instance between all open calls
        kind = _file_kind(path, kind)
        options = dict(storage_options=storage_options)
        # (global dataset, local datatree) pairs for each solution
        if kind == "grid":
            ds, dtree = open_atlas_grid(path, **options)
            solutions = ((ds, dtree),)
        elif kind == "elevation":
            ds, dtree = open_atlas_elevation(
                path, auto_complex=auto_complex, **options
            )
            solutions = ((ds, dtree),)
        else:
            dsu, dsv, dtu, dtv = open_atlas_transport(
                path, auto_complex=auto_complex, **options
            )
            solutions = ((dsu, dtu), (dsv, dtv))
        return kind, solutions

    def open_dataset(
        self,
        filename_or_obj,
        *,
        drop_variables=None,
        auto_complex: bool = True,
        group: str | None = None,
        kind: str | None = None,
        combine: bool = True,
        bounds: list | np.ndarray | None = None,
        spacing: float = 1.0 / 30.0,
        eps: float = 1e-3,
        storage_options: dict | None = None,
    ):
        kind, solutions = self._open(
            filename_or_obj, auto_complex, kind, storage_options
        )
        # get global dataset and local solution datatree
        i = _transport_index(group) if kind == "transport" else 0
        ds, dtree = solutions[i]
        # combine global and local solutions
        if combine and (kind != "grid") and not auto_complex:
            raise ValueError("Combining solutions requires auto_complex")
        elif combine:
            ds = CompactDataset(ds, spacing=spacing).combine_local(
                dtree, eps=eps, bounds=bounds
            )
        # return the dataset without any dropped variables
        return ds.drop_vars(drop_variables or [], errors="ignore")

    def open_datatree(
        self,
        filename_or_obj,
        *,
        drop_variables=None,
        auto_complex: bool = True,
        kind: str | None = None,
        storage_options: dict | None = None,
        **kwargs,
    ):
        kind, solutions = self._open(
            filename_or_obj, auto_complex, kind, storage_options
        )
        # group prefixes for global and local solutions
        if kind == "transport":
            groups = ("u/", "v/")
        elif kind == "elevation":
            groups = ("z/",)
        else:
            groups = ("",)
        # extract global and local solutions for each node type
        drop = dict(names=drop_variables or [], errors="ignore")
        nodes = {}
        for prefix, solution in zip(groups, solutions, strict=True):
            # extract global dataset and local solution datatree
            ds, dtree = solution
            # drop any requested variables and add to the datatree
            nodes[f"{prefix}global"] = ds.drop_vars(**drop)
            for name, local in dtree.children.items():
                local_ds = local.to_dataset().drop_vars(**drop)
                nodes[f"{prefix}local/{name}"] = local_ds
        # return the datatree with the requested datasets
        return xr.DataTree.from_dict(nodes)
