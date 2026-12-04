.. _release-v2.1.1:

================
:release:`2.1.1`
================

* ``refactor``: made the inference of minor constituents an option :pull:`272`
* ``refactor``: 1-liners in ``compute.py`` :pull:`272`
* ``refactor``: lunisolar ephemerides functions :pull:`272`
* ``feat``: added more constituent parameters for OTIS/ATLAS predictions :pull:`272`
* ``fix``: add option to return None and not raise error for Doodson numbers :pull:`272`
* ``docs``: add more definitions to the glossary :pull:`272`
* ``refactor``: moved constituent parameters function from ``predict`` to ``arguments`` :pull:`272`
* ``feat``: add functions for tide generating forces and potentials :pull:`272`
* ``fix``: variable typing for ``c`` in ``_constituent_parameters`` :pull:`272`
* ``test``: omit deprecated functions in coverage report :pull:`272`
* ``docs``: add ``toctree`` for ``io`` subdirectory :pull:`272`
* ``test``: add quick test for currents wrapper function :pull:`272`
* ``fix``: construct OTIS currents masks differently if not global :pull:`273`
* ``refactor``: renamed OTIS currents masks and bathymetry interpolation functions :pull:`273`
* ``refactor``: renamed extend array and matrix functions :pull:`273`
* ``docs``: add notebook showing tidal harmonic solver :pull:`275`
* ``fix``: implicit import of ellipsoid constants class :pull:`275`
* ``feat``: added inverse function to get currents from tide ellipse parameters :pull:`276`
* ``refactor``: use complex algebra to calculate tidal ellipse parameters :pull:`276`
* ``docs``: use ``importlib`` to prevent deprecation errors :pull:`276`
* ``fix``: spelling mistake for solve notebook
* ``refactor``: changed class name for ellipsoid parameters to datum :pull:`287`
* ``refactor``: move solve constants to subdirectory :pull:`287`
* ``refactor``: move the immutable parameters in timescale class :pull:`287`
* ``feat``: add capability to define a custom datum :pull:`287`
* ``refactor``: changed variable for setting global grid flag to ``is_global`` :pull:`287`
* ``fix``: doc strings for nodal arguments ``pu`` and ``pf`` :pull:`287`
* ``refactor``: use numpy ``pad`` to interpolate data to u and v nodes :pull:`287`
* ``feat``: can calculate polar stereographic distortion for distances :pull:`294`
* ``docs``: update links to CATS2008-v2023 :pull:`294`
* ``fix``: ``dtype`` suggestions :pull:`294`
* ``fix``: append v currents in TPXO9 only if netcdf to address :issue:`295` :pull:`294`
