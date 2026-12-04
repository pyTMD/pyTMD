.. _release-v3.0.4:

================
:release:`3.0.4`
================

* ``fix``: check if units attributes are valid for :discussion:`524` :pull:`528`
* ``docs``: add compute tides demo notebook :pull:`529`
* ``feat``: add attributes for constituents to output ``DataArrays`` :pull:`530`
* ``fix``: don't infer minor constituents with major frequencies :pull:`531`
* ``fix``: further generalize the load pole tide calculation :pull:`532`
* ``fix``: make sign convention a variable dependent on IERS convention :pull:`532`
* ``test``: add ocean and load pole tide test from John R :pull:`532`
* ``fix``: use geocentric latitude for body tides :pull:`533`
* ``feat``: add function to calculate tidal variations in EOPs :pull:`533`
* ``feat``: add function to compute geocentric latitudes :pull:`533`
* ``refactor``: split up IERS corrections into more functions :pull:`534`
* ``feat``: add radius and scalar product functions :pull:`534`
* ``refactor``: ``ruff`` format docs and notebooks :pull:`535`
* ``refactor``: make some SET corrections keyword arguments :pull:`535`
* ``chore``: bump ``timescale`` to ``0.1.1`` :pull:`535`
