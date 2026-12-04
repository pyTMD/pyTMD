.. _release-v3.0.1:

================
:release:`3.0.1`
================

* ``docs``: add citation to JOSS manuscript :pull:`502`
* ``refactor``: moved JPL kernel download function to ``datasets`` :pull:`503`
* ``feat``: add IERS ocean pole download function :pull:`503`
* ``ci``: add ruff format to PR checks :pull:`504`
* ``feat``: add functions for assigning coordinates to ``xarray`` ``Datasets`` :pull:`505`
* ``docs``: use ``xarray`` plotting instead of ``imshow`` in 2 notebooks :pull:`505`
* ``ci``: use ``pytest-coverage-comment`` and drop ``codecov`` usage :pull:`505`
* ``fix``: add coverage xml files to ``.gitignore`` :pull:`505`
* ``feat``: can change variable datatype in output ATLAS netCDF files :pull:`506`
* ``test``: using regional subsets for ``FES2014`` and ``TPXO9-atlas-v2`` :pull:`506`
* ``docs``: expand a little bit about nodal corrections :pull:`507`
* ``docs``: update ``.zenodo.json`` to add funding information :pull:`507`
* ``feat``: add writer for GOT-formatted ascii files :pull:`508`
* ``feat``: update ``README.md`` with About section :pull:`509`
* ``ci``: rename workflows to be shorter :pull:`509`
* ``ci``: add back ``macos-latest`` to list of runners :pull:`509`
* ``feat``: add zenodo option for fetching test data :pull:`509`
* ``feat``: add ``json`` load to ``URL`` class :pull:`509`
* ``fix``: increase test data timeout to ten minutes :pull:`509`
* ``docs``: add zenodo icon to badge :pull:`510`
* ``feat``: add LOD calculation from `Ray and Erofeeva (2014) <https://doi.org/10.1002/2013JB010830>`_ :pull:`511`
