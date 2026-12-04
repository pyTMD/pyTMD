.. _release-v2.2.5:

================
:release:`2.2.5`
================

* ``feat``: add option to include higher order polynomials in solution :pull:`411`
* ``feat``: add option to reduce to a set of constituents for :issue:`412` :pull:`413`
* ``fix``: Prevent ``extra_databases`` from overwriting main database :pull:`419`
* ``feat``: Add support for dictionary-format ``extra_databases`` :pull:`419`
* ``test``: Add sample extra database to tests :pull:`419`
* ``test``: Add test for correct reading of extra databases :pull:`419`
* ``test``: Update test to include dictionary extra databases :pull:`419`
* ``fix``: loading FES currents and ``nodal_modulation`` documentation :pull:`420`
* ``fix``: correctly reference local variable for FES currents :pull:`420`
* ``fix``: Correct documentation for ``nodal_modulation`` return values :pull:`420`
* ``fix``: pass ``**kwargs`` to load_database :pull:`421`
* ``fix``: verify all height and time variables are finite :pull:`421`
* ``chore``: update ``.gitignore`` :pull:`421`
* ``feat``: add function to get the x/y of a tidal ellipse :pull:`422`
* ``ci``: add paths for running workflows :pull:`422`
