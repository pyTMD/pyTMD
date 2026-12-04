.. _release-v2.0.3:

================
:release:`2.0.3`
================

* ``feat``: add basic variable typing to function inputs :pull:`174`
* ``feat``: added "one-liners" for long-period equilibrium tide (LPET), load pole tide (LPT) and ocean pole tide (OPT) :pull:`176`
* ``feat``: added option to change IERS mean or secular pole convention :pull:`176`
* ``feat``: added 2018 IERS secular pole convention :pull:`176`
* ``feat``: set ellipsoid name and output units as ``constants`` attributes :pull:`176`
* ``feat``: add `HAMTIDE11` model to address :issue:`179` :pull:`180`
* ``feat``: adding work for computing solid earth tides :pull:`186`
* ``feat``: add solid Earth tide (SET) correction program for files :pull:`186`
* ``feat``: add function for phase angles :pull:`186`
* ``test``: add solid Earth tide (SET) checks vs IERS and ICESat-2 :pull:`186`
* ``refactor``: renamed coordinate reference system conversion functions :pull:`174`
* ``refactor``: mapping notebooks for matplotlib 3.5 :pull:`182`
* ``fix``: setting directories for ``FES`` currents within ``model`` class :pull:`182`
* ``fix``: check if ``datetime`` before converting to seconds :pull:`186`
* ``fix``: copy inputs in cartesian to not modify original arrays :pull:`186`
* ``docs``: remove deprecated ``.rst`` files :pull:`174`
* ``docs``: update documentation to denote new solid Earth tide (SET) functionality :pull:`186`
