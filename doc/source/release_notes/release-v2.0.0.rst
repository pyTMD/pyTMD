.. _release-v2.0.0:

================
:release:`2.0.0`
================

- ``refactor``: single implicit import of ``pyTMD`` tools :pull:`130`
- ``refactor``: reorganization of tide model readers under ``io`` :pull:`132`
- ``refactor``: placed interpolation routines into new module :pull:`141`
- ``refactor``: move ``model`` class to ``io``
- ``feat``: add constants class for ellipsoidal and gravitational parameters :pull:`135`
- ``feat``: functions to read and interpolate from all constituents :pull:`137`
- ``feat``: new functions to output ATLAS, FES and GOT netCDF4 files :pull:`139`
- ``feat``: output variables for some standard epochs used within tide programs
- ``feat``: update forecast notebook with dynamic plotting
- ``fix``: copy input coordinates within read functions so they are not transformed
- ``docs``: update documentation for new structure
- ``docs``: standardized citation format throughout docstrings
- ``docs``: add release notes for all prior public releases
- ``docs``: add new ``pyTMD`` logo
- ``test``: read header from OPT test file and compare more variables
- ``test``: add tests for ``io`` methods
