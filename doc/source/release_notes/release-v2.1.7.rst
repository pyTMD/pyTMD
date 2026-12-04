.. _release-v2.1.7:

================
:release:`2.1.7`
================

* ``docs``: improve description of optional dependencies in examples
* ``fix``: use case insensitive assertions of string argument values :pull:`340`
* ``feat``: added bounded options for least squares solvers :pull:`341`
* ``feat``: add ``__models__`` with all model names in database :pull:`341`
* ``feat``: add function lists as ``__all__`` :pull:`341`
* ``feat``: add `Ray and Erofeeva (2014) <https://doi.org/10.1002/2013JB010830>`_ to the database for :issue:`327` :pull:`341`
* ``feat``: add minor inference for long period tides to address :issue:`327` :pull:`342`
* ``fix``: try inferring both long and short period tides for FES :pull:`343`
* ``refactor``: using new JSON dictionary format for model projections for :issue:`333` :pull:`345`
* ``docs``: add notebook with a cotidal chart for :issue:`344` and :discussion:`348` :pull:`345`
* ``docs``: update descriptions of coordinate reference systems
* ``feat``: add new functions to infer semi-diurnal and diurnal tides :pull:`346`
* ``feat``: use PREM as the default Earth model for Love numbers :pull:`347`
* ``feat``: compute delta times based on corrections type :pull:`347`
* ``feat``: add wrapper functions to read and interpolate constants :pull:`349`
* ``tests``: use simplified wrapper functions :pull:`349`
* ``feat``: updated computation of long-period equilibrium tides :pull:`349`
* ``feat``: add functions to append node tide equilibrium values to amplitudes :pull:`349`
* ``fix``: add messaging if there are no minor constituents to infer :pull:`349`
* ``feat``: can convert Doodson numbers formatted as strings :pull:`349`
* ``docs``: expand the glossary :pull:`349`
