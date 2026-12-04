.. _release-v2.0.5:

================
:release:`2.0.5`
================

* ``feat``: function to convert a string with time zone information to ``datetime`` :pull:`203`
* ``feat``: added option to change connection timeout to arcticdata and AVISO for :issue:`202` :pull:`205`
* ``feat``: download JPL kernel file if not currently existing :pull:`205`
* ``feat``: add functions to retrieve and revoke Earthdata tokens :pull:`209`
* ``fix``: don't set a default directory in ``tools`` for :issue:`202` :pull:`203`
* ``fix``: setting path to output file in scripts where not defined as an argument
* ``fix``: extract variables for `FES2012` ocean tide :pull:`212`
* ``docs``: update solid earth section :pull:`205`
* ``test``: add a time zone case to parsing :pull:`203`
