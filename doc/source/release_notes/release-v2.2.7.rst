.. _release-v2.2.7:

================
:release:`2.2.7`
================

* ``docs``: published rendered versions of notebooks for :issue:`394` :pull:`432`
* ``refactor``: move NOAA webservices API query functions to module :pull:`433`
* ``feat``: add simplified body tides from `Cartwright and Tayler (1971) <http://dx.doi.org/10.1111/j.1365-246X.1971.tb01803.x>`_ :pull:`436`
* ``ci``: bump python version to ``3.13`` :pull:`436`
* ``chore``: bump scipy version to ``1.16.0`` :pull:`436`
* ``docs``: improve comments on simplified body tides
* ``docs``: add link to contribution guidelines for :issue:`434` :pull:`437`
* ``docs``: update tidal spectra to add degree-3 tides :pull:`437`
* ``docs``: set images to latest ``ubuntu`` and ``python`` :pull:`438`
* ``fix``: replace invalid NOAA water level values :pull:`439`
* ``feat``: add anelastic correction for long-period body tides :pull:`439`
* ``test``: add check for long-period complex love numbers :pull:`439`
* ``feat``: Basic pixi setup :pull:`435`
* ``refactor``: unpin dependencies in ``pyproject.toml`` :pull:`440`
* ``docs``: add pixi to install instructions :pull:`440`
* ``refactor``: drop ``setuptools-scm`` dependency :pull:`441`
* ``refactor``: move scripts to be entry points :pull:`441`
* ``docs``: fix urls for moved scripts :pull:`442`
* ``fix``: argparse of entry points in docs :pull:`442`
* ``docs``: pixi as subsection on ``README.rst`` :pull:`443`
* ``feat``: update functions for diurnal complex love numbers :pull:`444`
* ``feat``: include mantle anelastic effects when inferring long-period tides :pull:`444`
* ``feat``: add option for mantle anelasticity for LPET predictions :pull:`444`
* ``refactor``: switch time decimal in pole tides to nominal years of 365.25 days :pull:`445`
* ``refactor``: convert angles with numpy ``radians`` and ``degrees`` functions :pull:`445`
* ``feat``: add ``arcs2rad`` and ``rad2arcs`` functions and use in conversions :pull:`445`
* ``refactor``: rename to ``asec2rad`` :pull:`446`
* ``fix``: return numpy arrays if cannot infer minor constituents :pull:`447`
* ``fix``: make long-period inference optional :pull:`447`
* ``refactor``: convert microarcseconds to radians with ``masec2rad`` function in ``math.py`` :pull:`448`
