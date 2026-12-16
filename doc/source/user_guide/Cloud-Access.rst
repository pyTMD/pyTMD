.. _cloud-access:

=================
Cloud Data Access
=================

.. important::
  Running these example recipes requires an :ref:`aws installation <development-install>` to include the optional dependencies.

.. note::
  Binary model files (``'OTIS'`` and ``'ATLAS-compact'`` formats) must be stored uncompressed for cloud access.
  Data are read from these files as byte ranges, which cannot be extracted from compressed (e.g. ``gzip``) files.

Access a model hosted on s3
===========================

GOT-netcdf
----------

.. include:: ./netCDF4-from-s3.py
    :literal:

OTIS
----

Binary files are read as byte ranges with ``fsspec``.
Pass ``storage_options={"anon": True}`` to read from public buckets without supplying credentials.

.. include:: ./OTIS-from-s3.py
    :literal:

Save model to a zarr store
==========================

.. include:: ./zarr-to-s3-obstore.py
    :literal:

.. note::
  Models only available in ascii format (e.g. ``'GOT-ascii'`` and ``'FES-ascii'``) may need to be converted to a more efficient format for cloud access.

Predict tides from model hosted on s3
=====================================

.. include:: ./zarr-predict.py
    :literal:

Use s3fs to setup a zarr store
==============================

The above examples use ``obstore`` to access a ``zarr`` store on AWS s3.
The ``s3fs`` package is an alternative method that uses a ``fsspec`` based store.

.. include:: ./setup-s3fs.py
    :literal:

Virtualize a model for cloud access
===================================

Model files can be indexed with `VirtualiZarr <https://virtualizarr.readthedocs.io>`_ into a reference store (e.g. using ``icechunk``) that points at byte ranges within the original files.
Using virtualization allows the original model files to be stored in the cloud alongside the additional small reference store.
The virtualized models can then be opened with ``xarray`` or ``zarr`` without reading the file headers.

- netCDF4 models can be indexed directly with the ``virtualizarr`` HDF5 parser
- ``OTIS`` binary models can be indexed from their record offsets as calculated in :py:mod:`pyTMD.io.OTIS`
