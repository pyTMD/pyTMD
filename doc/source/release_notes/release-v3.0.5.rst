.. _release-v3.0.5:

================
:release:`3.0.5`
================

* ``fix``: output data as a ``DataArray`` from ``extrapolate`` for :issue:`537` :pull:`538`
* ``feat``: allow caching of the KD-tree during extrapolation :pull:`540`
* ``refactor``: switch method for Legendre polynomials :pull:`541`
* ``test``: compare ``Plm`` and ``dPlm`` against prior values :pull:`541`
* ``fix``: handle the ``dPlm`` singularity at the poles :pull:`542`
* ``docs``: add geocentric latitude section :pull:`543`
* ``refactor``: clean up ``ephemerides`` method of calculating solid earth tides :pull:`543`
* ``ci``: bump versions for ``nodejs`` deprecation :pull:`543`
* ``ci``: smaller coverage reports :pull:`543`
* ``feat``: add tide-generating forces from Tamura (1982) :pull:`544`
* ``docs``: standardize how units are represented :pull:`544`
* ``refactor``: add more constituents to length of day :pull:`544`
* ``refactor``: make maximum degree (``lmax``) an argument :pull:`544`
* ``test``: add comparison of Legendre polynomials vs HW95 :pull:`544`
* ``docs``: standardize case of docstrings :pull:`545`
* ``refactor``: clean up ephemerides corrections for SE tides :pull:`546`
* ``refactor``: use Cartesian approach for TGF :pull:`547`
* ``feat``: new options for lunisolar ECEF XYZ :pull:`547`
* ``test``: add tests over all approximate lunisolar ECEF methods :pull:`547`
