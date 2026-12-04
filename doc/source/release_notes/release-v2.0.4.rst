.. _release-v2.0.4:

================
:release:`2.0.4`
================

* ``feat``: add basic file searching with glob strings in definition files for :issue:`183` :pull:`187`
* ``feat``: add parser for extracting constituents from filenames :pull:`187`
* ``feat``: updated model definition read function for currents :pull:`187`
* ``feat``: added iterative methods for converting from cartesian to geodetic :pull:`187`
* ``feat``: functions to calculate solar and lunar positions with ephemerides :pull:`187`
* ``feat``: add ``long_name`` and ``description`` attributes for current variables :pull:`188`
* ``feat``: allow netCDF4 and HDF5 outputs to be appended to existing files :pull:`192`
* ``feat``: add code of conduct :pull:`192`
* ``feat``: use a higher resolution estimate of the Greenwich hour angle :pull:`194`
* ``feat``: add new ``timescale`` class for time operations  :pull:`198`
* ``feat``: adding high resolution astronomical calculations :pull:`198`
* ``feat``: have default earth orientation parameters in ``eop`` module :pull:`198`
* ``feat``: add option for using higher resolution ephemerides from JPL :pull:`198`
* ``feat``: use ``einsum`` for combined matrix multiplications :pull:`198`
* ``feat``: allow epochs to be strings or ``np.deltatime64`` :pull:`200`
* ``refactor``: using ``pathlib`` to define and expand paths :pull:`187`
* ``refactor``: rename load_nodal_corrections to arguments :pull:`188`
* ``refactor``: make nominal love/shida numbers ``kwargs`` :pull:`191`
* ``refactor``: make mass ratios of sun/moon ``kwargs`` :pull:`191`
* ``refactor``: output solid earth corrections as XYZ :pull:`191`
* ``refactor``: change some variable names (``hour_angle``) :pull:`194`
* ``refactor``: make nutation angles a separate function :pull:`200`
* ``fix``: allow directory to be ``None`` for definition files case :pull:`187`
* ``fix``: include deprecated ``calc_astrol_longitudes`` in ``__init__.py`` :pull:`188`
* ``fix``: add descriptive exception when glob pattern doesn't find files for :issue:`183` :pull:`190`
* ``fix``: solar ephemeride function to include SSB-to-sun segment :pull:`192`
* ``fix``: remove binder links |cry| :pull:`198`
* ``docs``: add a line denoting new ``glob`` capability :pull:`187`
* ``docs``: add docstrings for solid earth sub-function inputs :pull:`187`
* ``docs``: add background section detailing methods :pull:`191`
* ``docs``: add code of conduct as separate page :pull:`200`
* ``docs``: expand on background reference systems :pull:`200`
* ``docs``: split optional and required dependencies :pull:`200`
* ``test``: added model definition file tests :pull:`187`
* ``test``: add geodetic conversion test :pull:`187`
* ``test``: add test for more derived attributes in model :pull:`188`
* ``test``: parse all multiple file types for constituent names :pull:`190`
* ``test``: test permanent tide conversion in solid earth :pull:`190`
* ``test``: get `IODEM3` from AWS s3 (NSIDC is currently down) :pull:`192`
* ``test``: add ``timescale`` checks for conversions and constants :pull:`198`
* ``test``: add test for leap seconds in ``timescale`` :pull:`198`


.. |cry|    unicode:: U+1F622 .. CRYING FACE
