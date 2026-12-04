.. _release-v2.1.8:

================
:release:`2.1.8`
================

* ``docs``: fix repository url fetch from ``Project-URL``
* ``docs``: update ``CITATION.cff`` to add version information
* ``docs``: add more definitions to glossary
* ``refactor``: convert Doodson coefficients table to JSON :pull:`353`
* ``feat``: added option to use Munk-Cartwright admittance interpolation for minor :pull:`353`
* ``feat``: add `Cartwright and Edden (1973) <http://dx.doi.org/10.1111/j.1365-246X.1971.tb01803.x>`_ table 1 :pull:`353`
* ``feat``: add `Cartwright and Tayler (1971) <http://dx.doi.org/10.1111/j.1365-246X.1973.tb03420.x>`_ table 5 :pull:`353`
* ``feat``: add function to parse Cartwright/Tayler/Edden tables :pull:`353`
* ``feat``: add functions to calculate UKHO Extended Doodson numbers for constituents :pull:`353`
* ``test``: add test for extended doodson :pull:`353`
* ``docs``: add citations to included data :pull:`353`
* ``fix``: remove default bounds being ``None`` for :issue:`356` :pull:`357`
* ``docs``: move notebooks to docs and use myst to render :pull:`359`
* ``fix``: correct error when using default bounds in ``extract_constants`` for :issue:`356` :pull:`359`
* ``fix``: correct ``TPXO10-atlas-v2`` binary grid filename for :issue:`358` :pull:`359`
* ``fix``: some `Cartwright and Edden (1973) <http://dx.doi.org/10.1111/j.1365-246X.1971.tb01803.x>`_ table entries :pull:`359`
* ``docs``: use cards for notebook examples page :pull:`360`
* ``fix``: GOT5.6 names in database and add ``'n2'`` :pull:`360`
* ``docs``: set card grid to be either 1, 2 or 4
* ``fix``: update ``pyproject.toml`` for ``doc`` build
* ``fix``: allow variable case for Doodson number formalisms :pull:`361`
* ``feat``: added property for Extended Doodson numbers :pull:`361`
* ``fix``: use Love numbers for long-period tides when inferring (won't affect tilt factors) :pull:`361`
* ``docs``: add form factor notebook for classifying regional tides :pull:`361`
