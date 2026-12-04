.. _release-v2.2.3:

================
:release:`2.2.3`
================

* ``feat``: add parsing more constituents for :issue:`351` :pull:`395`
* ``docs``: add figure for tidal spectra :pull:`395`
* ``feat``: option to set ``p'`` to 0 for ``sa`` and ``sta`` :pull:`396`
* ``docs``: add polar motion plot :pull:`396`
* ``docs``: add leap seconds to delta time plot :pull:`396`
* ``docs``: add more descriptors for constituents :pull:`396`
* ``test``: add check for climatologically affected constituents :pull:`396`
* ``docs``: add more background :pull:`397`
* ``docs``: use ``math`` format for inline variables :pull:`397`
* ``docs``: update delta time plot :pull:`397`
* ``docs``: add Astronomy card to background :pull:`397`
* ``docs``: move nutation to Astronomy :pull:`397`
* ``docs``: add geoid height section :pull:`397`
* ``refactor``: changed argument for method calculating mean longitudes :pull:`398`
* ``test``: added test for comparing mean longitude methods :pull:`398`
* ``docs``: add more to Astronomy background text :pull:`398`
* ``refactor``: split ICRS rotation matrix from the ITRS function :pull:`399`
* ``feat``: added function to correct for aberration effects :pull:`399`
* ``chore``: bump required ``timescale`` version to ``0.0.8`` :pull:`399`
* ``docs``: add more ``astro`` citations from comments :pull:`399`
* ``docs``: expand sidereal time subsection :pull:`400`
* ``docs``: add geodetic coordinate system paragraph :pull:`400`
* ``docs``: improvements to citations and references :pull:`400`
* ``docs``: add more terms to the glossary :pull:`400`
* ``docs``: make dynamical time a subsection in Time :pull:`400`
* ``docs``: add more notes to astro function docstrings :pull:`400`
* ``docs``: edit background text for clarity :pull:`401`
* ``feat``: add 1066A-N and 1066A-S Earth models to Love number calculation :pull:`402`
* ``feat``: add more ellipsoidal parameters to ``datum`` class :pull:`402`
* ``docs``: add section for Celestial Reference Systems :pull:`402`
* ``test``: add Love number ratio check :pull:`402`
* ``docs``: add reference to J. Wahr 1979 PhD thesis :pull:`402`
* ``docs``: add Love numbers plot from :cite:t:`Wahr:1979vx` :pull:`402`
* ``feat``: use string mapping to remap non-numeric Doodson numbers :pull:`404`
* ``feat``: added function to calculate equation of time :pull:`404`
* ``docs``: add inverse calculation of Doodson and Delaunay arguments :pull:`404`
* ``docs``: update constituent table :pull:`404`
* ``docs``: include LSSD to tide gauge comparison :pull:`404`
* ``docs``: update dictionary keys :pull:`404`
* ``feat``: use ``schureman_arguments`` function for FES nodal variables :pull:`405`
* ``refactor``: convert longitudes ``p`` and ``n`` to radians within ``nodal`` function :pull:`405`
* ``test``: moved ``astro`` tests into new module :pull:`405`
* ``feat``: added Schureman to list of M1 options in nodal arguments :pull:`406`
* ``test``: include schureman argument test at 1900 :pull:`406`
* ``fix``: use flexible case for mean longitude method strings :pull:`406`
