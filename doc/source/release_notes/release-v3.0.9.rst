.. _release-v3.0.9:

================
:release:`3.0.9`
================

* ``docs``: add "edit on github" link :pull:`591`
* ``fix``: resolve constituent file paths with ``from_dict`` for  :issue:`417` :pull:`592`
* ``test``: added a regression test asserting ``from_dict`` and ``from_file`` produce equivalent models both with and without a model directory. :pull:`592`
* ``feat``: added lunisolar equatorial coordinate functions :pull:`593`
* ``docs``: added constituent notations :pull:`593`
* ``docs``: added ecliptic plot :pull:`593`
* ``docs``: added zenith angle plot :pull:`593`
* ``feat``: added spherical linear interpolation (slerp) :pull:`593`
* ``docs``: added reference for slerp (Shoemake 1985) :pull:`593`
* ``docs``: square brackets for internal references :pull:`593`
* ``refactor``: replace assertions with exceptions :pull:`593`
* ``docs``: added geocentric Cartesian coordinate plot :pull:`594`
* ``docs``: fill in quadrants in cartesian plot :pull:`595`
* ``docs``: add link to doodson number in constituent table :pull:`595`
* ``docs``: add table of tidal classifications :pull:`595`
* ``docs``: add precession-nutation figure :pull:`596`
* ``docs``: set figure facecolor to match rtd theme :pull:`596`
* ``docs``: set figures without axes facecolor to match rtd theme :pull:`596`
* ``docs``: add a harmonic analysis section to background :pull:`597`
* ``docs``: bump all reference numbers after new section :pull:`597`
* ``docs``: add ``plot_html_show_source_link`` to ``conf.py`` :pull:`597`
* ``docs``: specify ``plot_formats`` for ``matplotlib`` ``plot_directive`` :pull:`597`
* ``docs``: spherical harmonics to background toc :pull:`598`
* ``docs``: number spherical harmonic equations :pull:`598`
* ``refactor``: standardize use of lambda (``lmda``) to denote longitudes :pull:`598`
* ``docs``: add section on ``type`` variable usage :pull:`599`
* ``docs``: add section on detecting high and low tides :pull:`599`
* ``refactor``: name ``drift`` type to ``trajectory`` to fit CF conventions (``drift`` still accepted as an alias) :pull:`599`
* ``test``: add tests for setting ``Dataset`` coordinate types :pull:`599`
* ``test``: ``ruff`` format some test modules :pull:`599`
* ``refactor``: handle coordinate conversion in ``_coords`` :pull:`599`
* ``docs``: add time zone recipe :pull:`600`
* ``docs``: change some icons to use ``octicons`` :pull:`600`
* ``docs``: add note about DST transitions :pull:`600`
* ``refactor``: convert time zones demo to notebook :pull:`601`
* ``docs``: add ``pandas`` demo to time zones notebook :pull:`601`
* ``docs``: use ``pandas`` for solve table :pull:`601`
* ``docs``: move units section in Getting Started :pull:`601`
* ``docs``: add some basic unit conversion examples :pull:`601`
* ``feat``: add ``pixi`` task to make clean docs :pull:`601`
* ``refactor``: create ``Dataset`` at the end of the solve fit loop :pull:`601`
* ``docs``: merge map and html table cells in solve notebook :pull:`602`
* ``docs``: add cropping demo to recipes :pull:`602`
* ``docs``: add tidal aliasing demo to recipes :pull:`602`
* ``refactor``: simplify ``ipyleaflet`` marker usage :pull:`602`
* ``docs``: add troubleshooting page to user guide :pull:`603`
* ``docs``: add chunking demo and expand crop demo :pull:`603`
* ``docs``: uniformity of header styles in ``*.rst`` files :pull:`603`
* ``docs``: clean up whitespace in ``*.rst`` files :pull:`603`
* ``refactor``: separated interpolation of admittances from inference functions :pull:`604`
* ``docs``: add mean longitude plots (S and H) :pull:`604`
* ``docs``: add lunar node cycle plot :pull:`604`
* ``test``: add check for short-term admittances :pull:`604`
* ``fix``: don't need ``p1`` in admittance function :pull:`604`
* ``fix``: use ``ValueError`` instead of bare ``Exception`` :pull:`604`
* ``docs``: reorganize API reference to new ``toctree`` :pull:`605`
* ``docs``: add buttons for API and troubleshooting :pull:`605`
* ``docs``: add JPL SPK file background page :pull:`605`
* ``feat``: add ``PYTMD_CACHE_DIR`` environ for overriding default cache :pull:`606`
* ``docs``: add a configuration section to install :pull:`606`
* ``docs``: improve ``:ref:`` usage throughout documentation :pull:`606`
* ``docs``: split Love numbers to new background section :pull:`607`
* ``docs``: expand on troubleshooting :pull:`607`
* ``docs``: expand references and citations :pull:`607`
* ``docs``: add nutation angles plot :pull:`607`
* ``docs``: add hover text to some terms in the glossary :pull:`607`
* ``docs``: add sidereal time plot with GMST/GAST/LMST :pull:`608`
* ``docs``: fix duplicate cell id in ``Cropping.ipynb`` :pull:`608`
* ``docs``: improve references to JPL ephemerides background :pull:`608`
* ``docs``: adjust geoid height svg fonts
* ``docs``: adjust nutation angle arcsecond symbol
