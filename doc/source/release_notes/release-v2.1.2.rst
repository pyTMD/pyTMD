.. _release-v2.1.2:

================
:release:`2.1.2`
================

* ``refactor``: use ``timescale`` for EOP and temporal operations :pull:`300`
* ``docs``: fix ``netCDF4`` urls :pull:`300`
* ``refactor``: remove older deprecated functions :pull:`300`
* ``feat``: add debug mode printing input arguments and additional information :pull:`300`
* ``feat``: wrapper to ``importlib`` for optional dependencies :pull:`300`
* ``feat``: add io for (geo)parquet datasets with geometry columns :pull:`303`
* ``feat``: make classes subscriptable and allow item assignment :pull:`303`
* ``fix``: default module import as ``class`` :pull:`303`
* ``feat``: add output ``to_file`` function :pull:`303`
* ``fix``: deprecation update to replace ``np.longcomplex`` :pull:`303`
* ``fix``: ``numpy`` 2.0 fix for time calculation :pull:`303`
* ``test``: add parquet io tests :pull:`303`
* ``fix``: prevent integer overflows with ``numpy`` 2.0 :pull:`304`
* ``docs``: add references to new PERTH5 software from Richard Ray :pull:`305`
* ``feat``: add wrapper function for normalizing angles :pull:`305`
* ``feat``: add functions to convert to and from Degree-Minutes-Seconds (DMS) :pull:`305`
* ``fix``: assert that data type is a known value :pull:`305`
* ``feat``: added new ``FES2022`` and ``FES2022_load`` to list of models :pull:`307`
* ``feat``: only download FES files if non-existent or updated :pull:`308`
* ``refactor``: add ``_jd_j2000`` variable instead of hard coded :pull:`308`
