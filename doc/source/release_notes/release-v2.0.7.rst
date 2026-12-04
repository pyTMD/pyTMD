.. _release-v2.0.7:

================
:release:`2.0.7`
================

* ``feat``: added model parameters for `CATS2008-v2023` :pull:`229`
* ``refactor``: changed ``ESR`` netCDF4 format to ``TMD3`` format :pull:`229`
* ``refactor``: place more imports behind try/except statements to reduce RTD build size :pull:`230`
* ``fix``: remove possible `crs` variables from output netCDF4 fields list :pull:`229`
* ``ci``: bump actions to python 3.11 :pull:`229`
* ``ci``: use ``mamba`` for CI builds :pull:`230`
* ``docs``: `switch to RTD <https://blog.readthedocs.com/use-build-os-config/>`_ ``build.os`` configuration :pull:`230`
