.. _release-v2.1.0:

================
:release:`2.1.0`
================

* ``fix``: revert TPXO9-atlas currents changes to separate dicts for :issue:`258` :pull:`259`
* ``test``: fix ``u`` and ``v`` for TPXO9-atlas netCDF :pull:`259`
* ``fix``: escape sequences in docstrings to raw :pull:`259`
* ``fix``: updated ssl context to fix deprecation error :pull:`259`
* ``docs``: update docstrings for ssl context :pull:`259`
* ``refactor``: use doodson arguments tables to calculate values :pull:`270`
* ``refactor``: rename ``phase_angles`` to ``doodson_arguments`` :pull:`270`
* ``refactor``: coordinate reference system class ``crs.py`` :pull:`270`
* ``refactor``: pass through ``VBox`` and ``HBox`` in ``tools.py`` :pull:`270`
* ``docs``: add link to TMD3 in ``Resources.rst`` :pull:`270`
* ``feat``: made keyword argument for selecting M1 coefficients :pull:`270`
* ``feat``: add initial solver for harmonic constants :pull:`270`
* ``chore``: include whitespace after commas :pull:`270`
* ``feat``: add function to create arguments coefficients table :pull:`270`
* ``test``: add check that arguments match prior version :pull:`270`
* ``docs``: started creating a glossary :pull:`270`
* ``docs``: add citation to Simon et al. (1994) :pull:`270`
* ``feat``: create arguments coefficients table for minor constituents :pull:`270`
* ``feat``: add function to calculate Doodson numbers for :discussion:`263` :pull:`270`
* ``refactor``: use mean lunar time as independent variable :pull:`270`
* ``refactor``: moved minor arguments calculation into new function :pull:`270`
* ``refactor``: implicit import of arguments :pull:`270`
* ``test``: add check for constants solve :pull:`270`
* ``feat``: add functions to convert to and from Doodson numbers :pull:`270`
* ``feat``: add option to output Cartwright numbers :pull:`270`
* ``feat``: add properties for Doodson and Cartwright numbers to ``constituents`` class :pull:`270`
* ``feat``: try to get the constituents of FES files :pull:`270`
