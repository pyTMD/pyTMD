.. _release-v2.1.5:

================
:release:`2.1.5`
================

* ``feat``: adding GOT5.5 and GOT download program :pull:`316`
* ``refactor``: renamed format for ``ATLAS`` to ``ATLAS-compact`` :pull:`316`
* ``refactor``: renamed format for ``netcdf`` to ``ATLAS-netcdf`` :pull:`316`
* ``refactor``: renamed format for ``FES`` to ``FES-netcdf`` and added ``FES-ascii`` :pull:`316`
* ``refactor``: renamed format for ``GOT`` to ``GOT-ascii`` and added ``GOT-netcdf`` :pull:`316`
* ``feat``: add JSON definition files for GOT5.5D and GOT5.6 :pull:`316`
* ``feat``: add support for constituents in PERTH5 tables :pull:`316`
* ``ci``: use upstream matlab TMD for OTIS comparison :pull:`316`
* ``feat``: include inference of ``eps2`` and ``eta2`` with GOT models :pull:`319`
* ``feat``: add attribute for minor constituents to model object :pull:`319`
* ``feat``: allow inferring only specific minor constituents :pull:`319`
* ``feat``: allow searching over iterable ``glob`` strings in definition files for :issue:`318` :pull:`319`
* ``feat``: add option to auto-detect definition file format for :issue:`318` :pull:`319`
* ``feat``: add back nodal arguments from PERTH3 for backwards compatibility :pull:`319`
* ``chore``: trim trim trailing whitespace :pull:`319`
* ``docs``: add GOT5.5 to getting started :pull:`319`
* ``refactor``: change ``'geotiff'`` to ``'GTiff'`` and ``'cog'`` for :issue:`320` :pull:`321`
* ``chore``: create ``pyproject.toml`` :pull:`321`
* ``refactor``: modernize build with ``pyproject.toml`` :pull:`322`
* ``feat``: add functions to calculate pole tides in cartesian coordinates for :issue:`323` :pull:`324`
* ``refactor``: renamed io for Desai ocean pole tide file to ``IERS`` :pull:`324`
* ``docs``: update prediction functions :pull:`324`
* ``fix``: don't overwrite ocean pole tide longitude in shift :pull:`325`
* ``test``: add more ocean pole tide verifications :pull:`325`
* ``feat``: add ECEF to ENU conversions :pull:`326`
* ``refactor``: use rotation matrix to convert from cartesian to spherical :pull:`326`
