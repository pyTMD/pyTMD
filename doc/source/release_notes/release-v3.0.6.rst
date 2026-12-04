.. _release-v3.0.6:

================
:release:`3.0.6`
================

* ``refactor``: split prediction functions into 4 modules :pull:`549`
* ``feat``: tinkering with calculating gravity tides :pull:`549`
* ``docs``: add autofunctions for legendre sub functions
* ``feat``: add body tide Love number tables for degree 4+ :pull:`551`
* ``test``: add degree-dependent Love number checks :pull:`551`
* ``feat``: add reader for ``FES-native`` netCDF4 files :pull:`552`
* ``feat``: add ``FES2022_native`` to providers :pull:`552`
* ``feat``: add ``FES2022_native`` to AVISO fetch script :pull:`552`
* ``docs``: add ``FES-native`` to ``io.FES`` documentation :pull:`552`
* ``docs``: add ``FES-native`` notes to getting started :pull:`552`
* ``feat``: add interpolators for unstructured datasets :pull:`552`
* ``feat``: add support for unstructured datasets :pull:`552`
* ``fix``: put barycentric interpolation in a loop :pull:`554`
* ``test``: add checks for unstructured grids :pull:`554`
* ``feat``: allow extrapolation from mesh :pull:`554`
* ``refactor``: split out gridded interpolation :pull:`554`
* ``ci``: use ``ubuntu-slim`` instances for lightweight ops :pull:`555`
* ``docs``: add demo for using the TICON-4 database :pull:`557`
* ``fix``: include ``'SGM'`` in constituent parsing (TICON-4's version of ``sigma1``) :pull:`557`
* ``refactor``: drop tidal spectra notebook from examples :pull:`557`
* ``docs``: update NOAA notebook to add interactive map :pull:`558`
* ``feat``: add builder for ``XSLT`` 1.0 stylesheets :pull:`558`
* ``test``: add NOAA check that stylesheet works :pull:`558`
* ``feat``: add stylesheet to NOAA active stations :pull:`559`
* ``test``: add NOAA active station test :pull:`559`
* ``docs``: auto-update map center if station is clicked :pull:`560`
* ``docs``: split up tide background pages :pull:`561`
