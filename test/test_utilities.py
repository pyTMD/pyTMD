#!/usr/bin/env python
"""
test_utilities.py (12/2020)
Verify file utility functions
"""

import io
import gzip
import pytest
import pathlib
import warnings
import pyTMD.datasets
import pyTMD.utilities

_default_directory = pyTMD.utilities.get_cache_path()


def test_hash():
    # get hash of compressed file
    ocean_pole_tide_file = pyTMD.utilities.get_cache_path(
        "opoleloadcoefcmcor.txt.gz"
    )
    # fetch file if it doesn't exist
    if not ocean_pole_tide_file.exists():
        pyTMD.datasets.fetch_iers_opole(directory=ocean_pole_tide_file.parent)
    TEST = pyTMD.utilities.get_hash(ocean_pole_tide_file)
    assert TEST == "9c66edc2d0fbf627e7ae1cb923a9f0e5"
    TEST = pyTMD.utilities.get_hash(
        ocean_pole_tide_file, include_algorithm=True
    )
    assert TEST == "md5:9c66edc2d0fbf627e7ae1cb923a9f0e5"
    # get hash of uncompressed file
    with gzip.open(ocean_pole_tide_file) as fid:
        TEST = pyTMD.utilities.get_hash(io.BytesIO(fid.read()))
        assert TEST == "cea08f83d613ed8e1a81f3b3a9453721"


@pytest.mark.parametrize(
    "URL",
    [
        "https://arcticdata.io/",
        "http://www.esr.org/research/polar-tide-models",
        "s3://pytmd-scratch/CATS2008.zarr",
    ],
    ids=["https", "http", "s3"],
)
def test_valid_url(URL):
    # test over some valid urls
    url = pyTMD.utilities.Path(URL).resolve()
    assert pyTMD.utilities.is_valid_url(url)


@pytest.mark.parametrize(
    "PATH",
    [
        pathlib.PurePosixPath("/home/user/data/CATS2008/grid_CATS2008"),
        pathlib.PureWindowsPath("C://Users/user/data/CATS2008/grid_CATS2008"),
        _default_directory.joinpath("CATS2008", "grid_CATS2008"),
    ],
)
def test_invalid_url(PATH):
    # test over some file paths
    path = pyTMD.utilities.Path(PATH).resolve()
    assert not pyTMD.utilities.is_valid_url(path)


@pytest.mark.parametrize(
    "URL",
    [
        "https://arcticdata.io/data/file.nc",
        "ftp://ftp.example.org/pub/file.nc",
        "s3://pytmd-scratch/CATS2008/grid_CATS2008",
        "gs://pytmd-scratch/CATS2008/grid_CATS2008",
        "gcs://pytmd-scratch/CATS2008/grid_CATS2008",
        "az://container/CATS2008/grid_CATS2008",
        "abfs://container/CATS2008/grid_CATS2008",
    ],
    ids=["https", "ftp", "s3", "gs", "gcs", "az", "abfs"],
)
def test_url_split(URL):
    # scheme and host are kept together as the first component
    parts = pyTMD.utilities.url_split(URL)
    scheme, _, rest = URL.rpartition("://")
    host, *paths = rest.split("/")
    assert parts == (f"{scheme}://{host}", *paths)
    # URLs are unchanged after resolving
    url = pyTMD.utilities.Path(URL).resolve()
    assert str(url) == URL
    assert pyTMD.utilities.is_valid_url(url)


@pytest.mark.parametrize(
    "URL",
    [
        "s3://pytmd-scratch/CATS2008/grid_CATS2008",
        "S3://pytmd-scratch/CATS2008/grid_CATS2008",
        "S3://pytmd-scratch",
    ],
    ids=["lower", "upper", "bucket-only"],
)
def test_s3_bucket(URL):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        bucket = pyTMD.utilities.s3_bucket(URL)
    assert bucket == "pytmd-scratch"
    assert not [
        w for w in record if issubclass(w.category, DeprecationWarning)
    ]
