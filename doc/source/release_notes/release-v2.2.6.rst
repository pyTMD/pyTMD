.. _release-v2.2.6:

================
:release:`2.2.6`
================

* ``fix``: ``codespell`` typo fixing :pull:`423`
* ``feat``: added extrapolation option for FES2014 download :pull:`424`
* ``fix``: revert SET free-to-mean conversion to 2023 version :pull:`424`
* ``ci``: fix paths to check if needing to run tests :pull:`424`
* ``docs``: autogenerate model table :pull:`426`
* ``docs``: include constituent table code for :issue:`425` :pull:`426`
* ``docs``: add back citations to models :pull:`427`
* ``chore``: removed functions that were moved to timescale :pull:`429`
* ``docs``: add table of tidal current directories :pull:`429`
* ``ci``: remove earthdata credentials :pull:`429`
* ``fix``: revert load pole tide to `IERS 1996 convention <https://ilrs.gsfc.nasa.gov/docs/1996/iers_1996_conventions.pdf>`_ definitions :pull:`430`
* ``fix``: mask mean pole values prior to valid epoch of convention :pull:`431`
