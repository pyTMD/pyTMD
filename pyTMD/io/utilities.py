#!/usr/bin/env python
"""
utilities.py
Written by Tyler Sutterley (12/2026)
Common utilities for reading files with xarray

PYTHON DEPENDENCIES:
    numpy: Scientific Computing Tools For Python
        https://numpy.org
        https://numpy.org/doc/stable/user/numpy-for-matlab-users.html
    xarray: N-D labeled arrays and datasets in Python
        https://docs.xarray.dev/en/stable/

UPDATE HISTORY:
    Updated 12/2026: moved subaccessor registration functions here
    Written 12/2026
"""

import re
import gzip
import pathlib
import warnings
import functools
import numpy as np
import xarray as xr
from xarray.core import extensions, indexing
from xarray.core.utils import equivalent
from xarray.backends import BackendArray
from pyTMD.utilities import Path
from collections.abc import Callable, Hashable, Sequence
from typing import Any

__all__ = [
    "detect_format",
    "detect_compression",
    "open_netcdf",
    "combine_attrs",
    "equivalent_attrs",
    "meta_array",
    "infer_dtype",
    "lazy_variable",
    "LazyMapArray",
    "lazy_map",
    "register_datatree_subaccessor",
    "register_dataset_subaccessor",
    "register_dataarray_subaccessor",
    "_complex_amplitude",
    "_combine_complex",
    "_bathymetry_mask",
    "_transport_to_current",
]


def detect_format(filename: str | pathlib.Path) -> str:
    """
    Detect tide file format based on file extension

    Parameters
    ----------
    filename: str or pathlib.Path
        Model file

    Returns
    -------
    format: str
        Model format

            - ``'ascii'``: ASCII format
            - ``'netcdf'``: netCDF4 format
    """
    filename = Path(filename).resolve()
    if re.search(r"(\.asc|\.d)(\.gz)?$", filename.name, re.IGNORECASE):
        # FES or GOT ASCII formats
        return "ascii"
    elif re.search(r"\.nc(\.gz)?$", filename.name, re.IGNORECASE):
        # FES or GOT netCDF4 formats
        return "netcdf"
    else:
        raise ValueError(f"Unrecognized file format: {filename}")


def detect_compression(filename: str | pathlib.Path) -> bool:
    """
    Detect if file is compressed based on file extension

    Parameters
    ----------
    filename: str or pathlib.Path
        Model file

    Returns
    -------
    compressed: bool
        Input file is ``gzip`` compressed
    """
    filename = Path(filename).resolve()
    return bool(re.search(r"\.gz$", filename.name, re.IGNORECASE))


def open_netcdf(
    filename: str | pathlib.Path,
    compressed: bool = False,
    chunks: int | dict | str | None = None,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Open a (possibly compressed) netCDF4 file with xarray

    Parameters
    ----------
    filename: str or pathlib.Path
        Path to the netCDF4 file
    compressed: bool, default False
        Whether the file is gzip compressed
    chunks: int, dict, str, or None, default None
        Variable chunk sizes for dask (see ``xarray.open_dataset``)
    **kwargs: additional keyword arguments
        Passed to ``xarray.open_dataset``

    Returns
    -------
    ds: xarray.Dataset
        The opened dataset
    """
    # tilde-expand a local input file
    filename = Path(filename).resolve()
    if isinstance(filename, pathlib.Path) and not filename.exists():
        raise FileNotFoundError(f"File not found: {filename}")
    # read a (possibly compressed) netCDF4-format file
    if compressed:
        # read gzipped netCDF4 file
        f = gzip.open(filename, "rb")
        ds = xr.open_dataset(f, chunks=chunks, **kwargs)
        # gzip streams can only be read sequentially: read all values
        # once rather than decompressing the file for every lazy read
        if chunks is None:
            ds = ds.load()
            # values are in memory: close the dataset and gzip stream
            ds.close()
            f.close()
    else:
        # read uncompressed netCDF4 file
        ds = xr.open_dataset(filename, chunks=chunks, **kwargs)
    # return the opened dataset
    return ds


def combine_attrs(
    attrs_list: list[dict],
    context: str | None,
    **kwargs: Any,
) -> dict:
    """
    Combine attributes from multiple datasets into a single dictionary
    merging conflicting values into a list

    Parameters
    ----------
    attrs_list: list of dict
        List of attribute dictionaries from multiple datasets
    context: str
        Context for the attributes being combined
    skip_keys: list of str, default ["units"]
        List of attribute keys to skip from comparison

    Returns
    -------
    result: dict
        Combined attributes dictionary
    """
    # set default keyword arguments
    skip_keys = kwargs.get("skip_keys", ["units"])
    # return an empty dictionary when no attributes are provided
    if not attrs_list:
        return {}
    # initialize combined attributes with the first dictionary in the list
    result = attrs_list[0].copy()
    append_keys = set()
    # for each attribute key, check if values are equivalent
    for attrs in attrs_list:
        for key, value in attrs.items():
            # skip keys that have already been identified as conflicts
            # and keys that should be skipped from comparison
            if key in append_keys or key in skip_keys:
                continue
            # check if the attribute values are equivalent
            if not equivalent_attrs(result.get(key), value):
                append_keys.add(key)
    # combine conflicting attributes into lists
    for key in append_keys:
        # build list of values for this key across all datasets
        combined_values = []
        for attrs in attrs_list:
            # check if the key is present
            # if a list or tuple: extend the combined values
            # if a single value: append to the combined values
            if key in attrs and isinstance(attrs[key], (list, tuple)):
                combined_values.extend(attrs[key])
            elif key in attrs:
                combined_values.append(attrs[key])
        # clean up combined results: removing duplicates and null values
        result[key] = sorted(set(filter(None, combined_values)))
        # if only one unique value remains, simplify back to a single value
        if len(result[key]) == 1:
            result[key] = result[key].pop()
    # return the combined attributes
    return result


def equivalent_attrs(a: object, b: object) -> bool:
    """
    Check if two attribute values are equivalent (ignoring case for strings)

    Adapted from ``xarray.structure.merge.equivalent_attrs``

    Parameters
    ----------
    a: object
        First attribute value
    b: object
        Second attribute value
    """
    # if both attributes are strings, compare them case-insensitively
    if isinstance(a, str) and isinstance(b, str):
        return equivalent(a.casefold(), b.casefold())
    # otherwise, compare the attributes directly
    # exceptions would indicate comparison is ambiguous
    try:
        return equivalent(a, b)
    except (TypeError, ValueError):
        return False


def align_arrays(*arrays: xr.DataArray) -> tuple[xr.DataArray, ...]:
    """
    Check that arrays share coordinates and give them all the
    dimension order of the first array, without reading any values
    """
    ref = arrays[0]
    # raises ValueError if indexes or dimension sizes differ
    # (apply_ufunc's default join is also "exact", so both paths match)
    aligned = xr.align(*arrays, join="exact", copy=False)
    out = []
    for a in aligned:
        if set(a.dims) != set(ref.dims):
            raise ValueError(
                f"lazy_map inputs must have the same dimensions: "
                f"{a.dims} != {ref.dims}"
            )
        # lazy transpose: only reorders the indexing key
        out.append(a.transpose(*ref.dims))
    return tuple(out)


def meta_array(array: xr.DataArray | np.ndarray) -> np.ndarray:
    """
    Zero-size array with the dimensions and type of an array

    Used to find the output type of a function without
    reading any data

    Adapted from ``dask.array.utils.meta_from_array``

    Parameters
    ----------
    array: xarray.DataArray or np.ndarray
        Input array
    """
    return np.empty((0,) * array.ndim, dtype=array.dtype)


def infer_dtype(
    func: Callable[..., np.ndarray],
    *arrays: xr.DataArray | np.ndarray,
) -> np.dtype:
    """
    Data type resulting from applying an elementwise function to arrays
    (as ``dask.array.core.apply_infer_dtype``)

    Parameters
    ----------
    func: callable
        Elementwise function of the arrays
    arrays: xarray.DataArray or np.ndarray
        Input arrays
    """
    with np.errstate(all="ignore"):
        return func(*map(meta_array, arrays)).dtype


def lazy_variable(
    dims: Hashable | Sequence[Hashable],
    array: BackendArray,
    attrs: dict | None = None,
) -> xr.Variable:
    """
    Wrap a lazy array as an ``xarray.Variable``

    Parameters
    ----------
    dims: str or tuple
        Dimension names of the variable
    array: xarray.backends.BackendArray
        Lazily-indexed array
    attrs: dict or None, default None
        Variable attributes
    """
    lazy = indexing.LazilyIndexedArray(array)
    # xarray annotates CopyOnWriteArray as taking duck arrays,
    # but wraps lazily-indexed arrays this way internally
    cow = indexing.CopyOnWriteArray(lazy)  # ty: ignore[invalid-argument-type]
    data = indexing.MemoryCachedArray(cow)
    return xr.Variable(dims, data, attrs=attrs)


class LazyMapArray(BackendArray):
    """
    Apply a function to lazily-indexed arrays when values are accessed

    Parameters
    ----------
    func: callable
        Elementwise function of the arrays
    arrays: xarray.DataArray
        Arrays with the same shape
    """

    def __init__(
        self, func: Callable[..., np.ndarray], *arrays: xr.DataArray
    ) -> None:
        self.func = func
        # only the variables are needed (no coordinates)
        self.variables = [a.variable for a in arrays]
        self.shape = self.variables[0].shape
        self.dtype = infer_dtype(func, *arrays)

    def _getitem(self, key: tuple) -> np.ndarray:
        # only read the requested values of each variable
        return self.func(*(v[key].values for v in self.variables))

    def __getitem__(self, key: indexing.ExplicitIndexer) -> np.ndarray:
        return indexing.explicit_indexing_adapter(
            key, self.shape, indexing.IndexingSupport.BASIC, self._getitem
        )


def lazy_map(
    func: Callable[..., np.ndarray],
    *arrays: xr.DataArray,
    keep_attrs: bool = False,
    **kwargs: Any,
) -> xr.DataArray:
    """
    Apply an elementwise function to ``DataArrays`` without loading
    lazily-indexed data

    Parameters
    ----------
    func: callable
        Elementwise function of the arrays
    arrays: xarray.DataArray
        Arrays with the same dimensions and coordinates
    keep_attrs: bool, default False
        Keep the attributes of the first array
    kwargs: dict
        Keyword arguments for ``func``
    """
    func = functools.partial(func, **kwargs)
    da = arrays[0]
    if (da.chunks is None) and not da.variable._in_memory:
        arrays = align_arrays(*arrays)
        array = LazyMapArray(func, *arrays)
        attrs = dict(da.attrs) if keep_attrs else None
        variable = lazy_variable(da.dims, array, attrs=attrs)
        return xr.DataArray(variable, coords=da.coords, name=da.name)
    # dask or in-memory arrays
    dtype = infer_dtype(func, *arrays)
    return xr.apply_ufunc(
        func,
        *arrays,
        dask="parallelized",
        output_dtypes=[dtype],
        keep_attrs=keep_attrs,
    )


class _SubAccessor:
    """
    Descriptor attaching a subaccessor to a ``tmd`` accessor

    Based on ``xarray.core.extensions.CachedAccessor``

    Parameters
    ----------
    accessor: type
        Subaccessor class
    parent: str
        Attribute of the parent accessor holding the xarray object
    """

    def __init__(self, accessor: type, parent: str):
        self._accessor = accessor
        self._parent = parent

    def __get__(self, obj, cls):
        if obj is None:
            return self._accessor
        return self._accessor(getattr(obj, self._parent))


def _register_subaccessor(name: str, cls: type, parent: str):
    """
    Register a subaccessor ``name`` on the ``tmd`` accessor ``cls``

    Based on ``xarray.core.extensions._register_accessor``
    """

    def decorator(accessor):
        if hasattr(cls, name):
            warnings.warn(
                f"registration of subaccessor {accessor!r} under name "
                f"{name!r} for {cls!r} is overriding a preexisting attribute",
                extensions.AccessorRegistrationWarning,
                stacklevel=2,
            )
        setattr(cls, name, _SubAccessor(accessor, parent))
        return accessor

    return decorator


def register_datatree_subaccessor(name):
    """Register a custom subaccessor on ``DataTree`` objects

    Parameters
    ----------
    name: str
        Name of the subaccessor
    """
    from .dataset import DataTree

    return _register_subaccessor(name, DataTree, "_dtree")


def register_dataset_subaccessor(name):
    """Register a custom subaccessor on ``Dataset`` objects

    Parameters
    ----------
    name: str
        Name of the subaccessor
    """
    from .dataset import Dataset

    return _register_subaccessor(name, Dataset, "_ds")


def register_dataarray_subaccessor(name):
    """Register a custom subaccessor on ``DataArray`` objects

    Parameters
    ----------
    name: str
        Name of the subaccessor
    """
    from .dataset import DataArray

    return _register_subaccessor(name, DataArray, "_da")


def _complex_amplitude(
    amplitude: np.ndarray,
    phase: np.ndarray,
    sign: int = -1,
    masked: bool = False,
) -> np.ndarray:
    """
    Convert polar coordinates (amplitude and phase) to complex amplitudes

    Parameters
    ----------
    amplitude: np.ndarray
        Amplitude of the complex number
    phase: np.ndarray
        Phase of the complex number in degrees
    sign: int, default -1
        Sign for the imaginary component
    masked: bool, default False
        Mask values where both amplitude and phase are zero

    Returns
    -------
    hc: np.ndarray
        Complex amplitude of the constituent
    """
    # calculate complex amplitude from amplitude and phase lag
    hc = amplitude * np.exp(1j * sign * np.radians(phase))
    # valid where amplitude or phase is nonzero
    if masked:
        hc = np.where((amplitude != 0) | (phase != 0), hc, np.nan * (1 + 1j))
    # return the complex amplitudes
    return hc


def _combine_complex(
    real: np.ndarray,
    imag: np.ndarray,
    sign: int = -1,
) -> np.ndarray:
    """
    Combine real and imaginary components into a complex array

    Parameters
    ----------
    real: np.ndarray
        Real component
    imag: np.ndarray
        Imaginary component
    sign: int, default -1
        Sign for the imaginary component

    Returns
    -------
    hc: np.ndarray
        Complex amplitude of the constituent
    """
    # combine real and imaginary components into a complex array
    return real + 1j * sign * imag


def _bathymetry_mask(
    bathymetry: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Wet points are where the mask is valid and bathymetry is positive

    Parameters
    ----------
    bathymetry: np.ndarray
        Bathymetry values
    mask: np.ndarray
        Mask values
    """
    return np.minimum(mask, bathymetry > 0)


def _transport_to_current(
    transport: np.ndarray,
    bathymetry: np.ndarray,
    masked: bool = True,
) -> np.ndarray:
    """
    Divide transports by bathymetry to convert to currents

    Parameters
    ----------
    transport: np.ndarray
        Transport values
    bathymetry: np.ndarray
        Bathymetry values
    masked: bool, default True
        Mask values where bathymetry is zero

    Returns
    -------
    current: np.ndarray
        Current values
    """
    # divide transport by bathymetry to get current
    # ignore divide by zero and invalid value warnings
    with np.errstate(divide="ignore", invalid="ignore"):
        current = transport / bathymetry
    # valid where bathymetry is nonzero
    if masked:
        current = np.where(bathymetry != 0, current, np.nan * (1 + 1j))
    # return the current array
    return current
