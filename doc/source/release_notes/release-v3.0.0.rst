.. _release-v3.0.0:

==================
`Release v3.0.0`__
==================

* ``refactor``: rewrite ``io`` routines to use xarray :pull:`486`
* ``feat``: unit-aware conversions with ``pint`` :pull:`486`
* ``ci``: don't run actions for ``[WIP]`` PRs :pull:`486`
* ``refactor``: restructure json files to ``z``, ``u``, ``v`` format :pull:`486`
* ``refactor``: reduce to only dataset predict (now ``time_series``) :pull:`486`
* ``refactor``: update variable case for :issue:`100` :pull:`486`
* ``test``: ignore ``pyproj`` warnings :pull:`486`
* ``docs``: run readthedocs in ``dev`` env :pull:`486`
* ``test``: add check for ``interp1d`` arrays :pull:`486`
* ``feat``: added function to reduce NOAA prediction stations to active :pull:`486`
* ``feat``: added function to check if a dependency is available :pull:`486`
* ``feat``: create ``pathlib.Path`` subclass for allow s3 :pull:`486`
* ``feat``: added detection functions for compression and model format :pull:`486`
* ``fix``: add ``m1a`` and ``m1b`` to nodal corrections :pull:`486`
* ``docs``: add netcdf from s3 recipe :pull:`486`
* ``docs``: add grant numbers for SLH and LP :pull:`487`
* ``docs``: paper edits from Laurie Padman :pull:`487`
* ``test``: add tests against ``PERTH5`` :pull:`488`
* ``refactor``: merge minor constituent inference loop :pull:`488`
* ``docs``: update module docstrings :pull:`488`
* ``feat``: add functions to transform coordinates to ``DataArrays`` :pull:`489`
* ``ci``: only run workflow to publish to `PyPI <https://pypi.org/project/pyTMD/>`_ when formally released
* ``chore``: ``ruff`` format for :issue:`100` :pull:`493`
* ``docs``: add transition guide for v3 :pull:`497`
* ``docs``: only use moderate resolution coastlines :pull:`498`
* ``docs``: add reference to TMD2.5 :pull:`501`

.. __: https://github.com/pyTMD/pyTMD/releases/tag/3.0.0-beta-3
