.. _release-v2.2.9:

================
:release:`2.2.9`
================

* ``refactor``: generalize the calculation of body tides for degrees 3+ :pull:`467`
* ``docs``: added IERS Conventions references for Love number calculations :pull:`467`
* ``docs``: add a draft of a JOSS paper :pull:`415`
* ``ci``: add JOSS paper build :pull:`415`
* ``docs``: add non-antarctic pyTMD use cases for :issue:`416`  :pull:`415`
* ``docs``: add cite to ESA cci+ velocities :pull:`415`
* ``docs``: add doi for Kantha and Clayson :pull:`415`
* ``docs``: mention ``PERTH`` is Fortran software :pull:`415`
* ``fix``: typo :pull:`466` :pull:`415`
* ``docs``: add blurbs about the harmonic method :pull:`415`
* ``docs``: add tide potential catalog table :pull:`415`
* ``ci``: add environmental variable for paper path :pull:`415`
* ``docs``: add spherical harmonic plots :pull:`415`
* ``docs``: add table of max tide potential :pull:`415`
* ``chore``: add more ``ruff`` lint parameters :pull:`415`
* ``refactor``: functional access to downloading scripts for :issue:`470` :pull:`415`
* ``docs``: expand on the directory structure :pull:`415`
* ``docs``: update programs for downloading from ArcticData, GOT or AVISO for :issue:`469` :pull:`415`
* ``docs``: add admonitions noting models will need to be downloaded :pull:`415`
* ``docs``: admonition in ``xarray`` recipe :pull:`415`
* ``test``: add developer download routines for :issue:`471` :pull:`415`
* ``fix``: make ``pixi`` tasks associated with features for :issue:`472` :pull:`415`
* ``docs``: update data access for :issue:`470` :pull:`415`
* ``docs``: add notes about AVISO+ registration :pull:`415`
* ``fix``: move ``xarray`` to ``all`` dependencies :pull:`415`
* ``docs``: fix ``pytest`` parallel for :issue:`473` :pull:`415`
* ``ci``: refactor to use ``pixi`` :pull:`415`
* ``ci``: fetch data from open repository :pull:`415`
* ``ci``: no longer reliant on AWS s3 :pull:`415`
* ``refactor``: remove ``environment.yml`` and add ``pixi`` task to export :pull:`415`
* ``chore``: clean up ``pyproject.toml`` :pull:`415`
* ``docs``: change build from ``micromamba`` to ``pixi`` :pull:`415`
* ``docs``: add note for fetching test data for :issue:`471` :pull:`415`
* ``ci``: drop ``macos-latest`` build |cry| :pull:`415`
* ``docs``: add acknowledgment to our JOSS reviewers :pull:`474`
* ``test``: fix ``pixi`` task for testing :pull:`475`
* ``feat``: can solve with inferred minor constituents (post-fit) :pull:`476`
* ``docs``: add ``:py:func:`` and ``:py:class:`` pointers :pull:`477`
* ``refactor``: remove some deprecated functions :pull:`477`
* ``feat``: added option to use memory mapping for reading large files :pull:`478`
* ``feat``: create ``fetch`` class to group fetching functions :pull:`479`
* ``fix``: assign order to ``reshape`` if not using ``mmap`` :pull:`479`
* ``refactor``: change default directory for tide models to cache :pull:`481`
* ``feat``: add ``platformdirs`` to dependencies :pull:`481`
* ``fix``: simplify ``pixi`` build with ``matplotlib-base`` :pull:`482`
* ``docs``: elaborate on Julian centuries :pull:`482`
* ``fix``: skip 4 bytes if no boundary conditions :pull:`482`
* ``feat``: added ``crs`` property for model coordinate reference system :pull:`483`
* ``fix``: include filtering mask out from possible parsed names :pull:`483`
* ``feat``: added ``crs`` property for model coordinate reference system :pull:`483`
* ``feat``: added ``is_global`` property for models covering a global domain :pull:`483`
* ``feat``: added ``pad`` function to pad global datasets along boundaries :pull:`483`
* ``feat``: added ``inpaint`` function to fill missing data in datasets :pull:`483`
* ``feat``: add projection info for all models to ``database.json`` :pull:`483`
* ``feat``: add dataarray accessor for amplitude and phase :pull:`483`

.. |cry|    unicode:: U+1F622 .. CRYING FACE
