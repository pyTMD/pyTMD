.. _release-v3.0.8:

================
:release:`3.0.8`
================

* ``feat``: added inverse distance weighting (IDW) extrapolation :pull:`577`
* ``refactor``: move ellipsoid and love number parameters to ``earth`` module :pull:`577`
* ``refactor``: use ``scipy.spatial.KDTree`` as ``cKDTree`` is now an alias :pull:`577`
* ``feat``: add ``exists`` to ``URL`` class :pull:`577`
* ``refactor``: improve ``body_tide`` computational times :pull:`578`
* ``test``: add unit tests for body tides using HW1995 and W1990 :pull:`578`
* ``test``: update random integers for new ``numpy`` syntax :pull:`578`
* ``fix``: aberration in solar longitude had radians conversion twice :pull:`578`
* ``fix``: ``solar_distance`` needed ``ephemerides`` keyword argument :pull:`578`
* ``docs``: update references to IERS chapter 5 tables :pull:`578`
* ``chore``: update ``pixi.lock`` to version 7 :pull:`578`
* ``docs``: add more information to getting started section :pull:`579`
* ``feat``: updated constituent parameters function to use dictionaries :pull:`580`
* ``feat``: add Kronecker delta function :pull:`580`
* ``docs``: add zenith angle function and term to glossary :pull:`580`
* ``docs``: use lower case terms where applicable :pull:`580`
* ``docs``: expand spherical harmonics page :pull:`580`
* ``docs``: use ``LaTeX`` math in docstrings :pull:`580`
* ``test``: update constituent and math tests :pull:`580`
* ``chore``: bump ``pixi`` ci versions :pull:`580`
* ``ci``: add ``sphinx`` build check :pull:`580`
* ``test``: add ``ValueError`` to NOAA tests :pull:`580`
* ``docs``: add to ``Astronomy`` :pull:`581`
* ``docs``: define ``n`` in the legendre polynomial calculation :pull:`581`
* ``docs``: bold font in some lists :pull:`581`
* ``ci``: archive sphinx warnings to artifact :pull:`582`
* ``docs``: add ``numfig_format`` filter :pull:`583`
* ``ci``: add ``--fail-on-warning`` and ``--keep-going`` to ``SPHINXOPTS`` :pull:`583`
* ``docs``: expand ephemerides section :pull:`584`
* ``docs``: eq-eq had duplicate info from sidereal time :pull:`584`
* ``docs``: add approximate method table :pull:`584`
* ``docs``: add tide correction table :pull:`584`
* ``docs``: add to glossary :pull:`585`
* ``docs``: add extrapolation notebook :pull:`585`
* ``feat``: add ``is_geographic`` to ``inpaint`` :pull:`585`
* ``refactor``: use ``_build_tree`` in ``inpaint`` :pull:`585`
* ``fix``: ``lint`` issues by breaking up imports :pull:`586`
* ``fix``: ``lint`` apply ``E401`` fixes (break up imports) :pull:`586`
* ``fix``: ``ruff check --select SIM118,UP034,F541,UP004 --fix .`` :pull:`586`
* ``docs``: add steps for calculating solid earth tides :pull:`587`
* ``docs``: add initial gravity tide section :pull:`587`
* ``docs``: renumber all equations after gravity tides addition :pull:`587`
* ``docs``: convert Install page to ``myst-nb`` :pull:`588`
* ``feat``: allow for encrypted ftp connections :pull:`589`
* ``feat``: can get github url of an item in the project repo :pull:`589`
* ``docs``: update resources list :pull:`589`
* ``docs``: add some notes to background :pull:`589`
* ``docs``: add Lambeck (1980) to citations :pull:`589`
