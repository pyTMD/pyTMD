.. _release-v2.1.9:

================
:release:`2.1.9`
================

* ``feat``: add spherical harmonic functions :pull:`362`
* ``refactor``: move generic ``astro`` functions to ``math.py`` :pull:`362`
* ``feat``: add function to calculate altitude, azimuth and D :pull:`362`
* ``test``: add test for unnormalized legendre polynomials :pull:`362`
* ``test``: moved ``normalize_angle`` test to ``test_math.py`` :pull:`362`
* ``test``: add ECEF to altaz test at USNO :pull:`362`
* ``feat``: add calculation of zenith angle :pull:`363`
* ``test``: add zenith angle test :pull:`363`
* ``feat``: expose buffer distance to crop tide model data for :issue:`367` :pull:`368`
* ``test``: add constituent parameter test :pull:`368`
* ``ci``: add windows build for :issue:`98` :pull:`369`
* ``fix``: omega and phase in constituent parameters :pull:`369`
* ``refactor``: move body tide Love/Shida numbers to ``arguments`` :pull:`369`
* ``test``:  create test files from matlab program for comparison :pull:`369`
* ``fix``: add ``missing_ok`` to deletions in tests :pull:`369`
* ``fix``: verify that file objects are closed in ``test_spatial`` :pull:`369`
* ``fix``: latest TMD3 current variable names for :issue:`370` :pull:`371`
* ``feat``: add tidal aliasing period calculation function :pull:`371`
* ``fix``: add latitude and longitude as potential dimension names :pull:`371`
* ``docs``: use ``sphinxcontrib-bibtex`` to build bibliography :pull:`372`
* ``refactor``: moved check points function to ``compute`` :pull:`372`
* ``docs``: unify all references to a single page :pull:`372`
* ``docs``: rearrange toctrees
