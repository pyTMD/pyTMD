.. _release-v3.1.0:

================
:release:`3.1.0`
================

* ``feat``: added more options to compute nutation angles :pull:`610`
* ``feat``: added more options to compute mean obliquity :pull:`610`
* ``feat``: added more options to compute equation of the equinoxes :pull:`610`
* ``refactor``: split equation of the equinoxes into a separate function :pull:`610`
* ``fix``: use ``np.where`` to adjust longitudinal convention :pull:`610`
* ``fix``: table column format types (``i4`` and ``f8``) :pull:`610`
* ``docs``: use ``Lato`` in plots to match RTD sphinx theme :pull:`610`
* ``docs``: use ``rcParams`` to set ``facecolor`` :pull:`610`
* ``test``: add GAST and eqeq test :pull:`610`
* ``test``: add ``URLError`` to exceptions :pull:`610`
* ``docs``: add perigee / perihelion schematics :pull:`611`
* ``docs``: reorganize nodal precession to astronomy :pull:`611`
* ``docs``: add a sample high/low tide plot :pull:`611`
* ``feat``: lazy regional cropping of chunked/netCDF grids via ``tmd.crop`` with dateline-safe longitude windows :pull:`613`
* ``feat``: crop unstructured finite element meshes via element ``isel`` without materializing the full mesh :pull:`613`
* ``fix``: treat 0-360 inclusive grids as global and drop duplicated meridian in wrap crop :pull:`613`
* ``fix``: keep FES amplitudes when phase is 0 (only mask where both amplitude and phase are zero) :pull:`613`
* ``test``: cover regional crop and Pacific longitude wrap, and add FES windowed-read benchmark script :pull:`613`
* ``fix``: reduce constituents before extracting model in ``model.open_dataset()`` :pull:`616`
* ``refactor``: use ``build_logger`` to handle logging to stream and ``logging.getLogger`` in individual functions :pull:`619`
* ``refactor``: use ``np.hypot`` to calculate harmonic amplitudes and euclidean distances :pull:`619`
* ``docs``: add initial finite element section to background and a tip for Love numbers :pull:`619`
* ``docs``: update ``pixi`` tasks for building documentation (removes ``Makefile`` and ``make.bat``) :pull:`620`
* ``refactor``: used ``taplo`` to format ``pyproject.toml`` :pull:`620`
* ``feat``: add function for converting ocean models to SH coefs :pull:`621`
* ``docs``: add more bullets to troubleshooting :pull:`621`
* ``docs``: add more notes to Love/Shida numbers :pull:`621`
* ``docs``: update geoid height figure to add orthometric height :pull:`621`
* ``docs``: add geodetic coordinates figure :pull:`621`
* ``docs``: more blurbs about time :pull:`621`
* ``feat``: add LLN reader to ``earth`` :pull:`621`
* ``feat``: add 3 different LLN datasets :pull:`621`
* ``feat``: added recurrence function for Legendre polynomials :pull:`621`
* ``feat``: added option to calculate fully-normalized Legendre polynomials :pull:`621`
* ``feat``: add spherical harmonic prediction program :pull:`621`
* ``feat``: add minor infer for spherical harmonics :pull:`621`
* ``test``: compare HW95 Legendre versus Mohlenkamp :pull:`621`
* ``fix``: try fetching from both providers :pull:`621`
* ``fix``: put try/except in ``fetch_test_data`` function :pull:`621`
* ``fix``: modulate load Love numbers for FCN resonance :pull:`622`
* ``feat``: add variable attributes to output SH dataset :pull:`622`
* ``test``: add nutation angle check against NOAJ values :pull:`623`
* ``test``: add a sidereal time check against NAOJ values :pull:`623`
* ``fix``: add SH time series functions to ``__all__`` :pull:`623`
* ``feat``: add documentation link checker :pull:`623`
* ``docs``: add citation to Ray and Sanchez 1989 TM :pull:`623`
* ``fix``: mask ATLAS 0 values to ``NaN`` :pull:`624`
* ``fix``: set ``drop`` to ``False`` to prevent problems when merging :pull:`624`
* ``fix``: mask where there are invalid bathymetries :pull:`625`
* ``docs``: update ``ocean_harmonics`` comments and docstrings :pull:`625`
* ``refactor``: move ``ocean_harmonics`` into ``solve`` :pull:`626`
* ``feat``: add initial load tide calculator ``crustal_loading`` :pull:`626`
* ``refactor``: switch convention back to ``clm``/``slm`` :pull:`627`
* ``feat``: added function to estimate seawater densities :pull:`627`
* ``fix``: node equilibrium for  :issue:`628` :pull:`629`
* ``fix``: create download directory for test data if calling ``_zenodo`` or ``_figshare`` functions directly :pull:`629`
* ``feat``: add back USAP-DC access program :pull:`630`
* ``docs``: add USAP-DC registration information for getting access tokens :pull:`630`
* ``feat``: add Green's function crustal loading calculator :pull:`631`
* ``refactor``: split ``SHA`` from crustal loading :pull:`631`
* ``feat``: added grid cell area calculators for different crs :pull:`631`
* ``feat``: added function to convert coordinates to geographic :pull:`631`
* ``feat``: add ``io`` wrapper functions for datasets and datatrees :pull:`631`
* ``feat``: add more stable factorial terms to prevent overflow :pull:`631`
* ``feat``: add new ``EarthModel`` and ``EarthLayer`` classes :pull:`631`
* ``docs``: add harmonic summation and greens function to API refs :pull:`631`
* ``docs``: add Green's function section :pull:`631`
* ``refactor``: set default mean longitudes to use ``IERS`` :pull:`631`
* ``docs``: forgot to add Hobson (1955) to the bibtex file
* ``refactor``: use a unit vector relation for P21 :pull:`634`
* ``refactor``: use 100 reference angles for cached Green functions :pull:`634`
* ``docs``: add asymptotic solution used in horizontal displacements :pull:`634`
* ``refactor``: use half spherical cap radius for coincident points :pull:`634`
* ``docs``: expand documentation for hyperslab functions :pull:`635`
* ``feat``: add ``greater_close`` and ``less_close`` comparison functions to ``math`` :pull:`635`
* ``refactor``: rename some variables for continuity :pull:`635`
