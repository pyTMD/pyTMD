.. _release-v2.0.1:

================
:release:`2.0.1`
================

* ``feat``: default geotiff output as cog
* ``feat``: added default field mapping for reading from netCDF4/HDF5 :pull:`152`
* ``feat``: split netCDF4 output for ``grid`` and ``drift`` types to address :issue:`154` :pull:`159`
* ``feat``: use debug level logging instead of import warnings in ``tools.py`` to address :issue:`156` :pull:`159`
* ``feat``: add ``time series`` type to address :discussion:`153` :pull:`162`
* ``fix``: verify warnings have type and only show once :issue:`146` :pull:`147`
* ``fix``: pin ``scipy`` to 1.9.3 for `scipy/scipy#17716 <https://github.com/scipy/scipy/issues/17716>`_ :pull:`147`
* ``fix``: use default context from ``utilities`` module :pull:`147`
* ``fix``: include more possible dimension names for ``grid`` and ``time series`` outputs :pull:`163`
* ``test``: add default field mapping test :pull:`152`
* ``test``: validate gridded and time series netCDF/HDF5 io :pull:`163`
* ``docs``: update documentation colors to match new logo
* ``docs``: don't have metavar for ``--tide`` to address :issue:`155` :pull:`159`
* ``docs``: updated v2 link for Arc2km to address :issue:`157` :pull:`159`
