.. _release-v2.1.6:

================
:release:`2.1.6`
================

* ``refactor``: use JSON database for known model parameters for :issue:`328` :pull:`329`
* ``feat``: added new ``TPXO10-atlas-v2`` to list of models :pull:`329`
* ``feat``: generalize hash function to use any available algorithm :pull:`329`
* ``fix``: use model name in default output filename for definition file case :pull:`329`
* ``refactor``: create database from providers :pull:`329`
* ``refactor``: drop support for the ascii definition file format :pull:`329`
* ``docs``: add model providers section to contributions :pull:`329`
* ``ci``: add GitHub Action to update ``database.json`` :pull:`330`
* ``feat``: Add additional models to provider JSON :pull:`331`
* ``fix``: add parse constituents back to model load :pull:`331`
* ``fix``: drop constituents from database :pull:`331`
* ``ci``: only run ``pytest`` action if secrets are accessible :pull:`331`
* ``refactor``: use idealized Azimuthal equidistant for Arctic models :pull:`332`
* ``fix``: deprecation in case where an array is output to scalars :pull:`332`
* ``fix``: j1 and theta for FES type models for :issue:`335` :pull:`336`
* ``fix``: nodal corrections for ``eps2`` and ``eta2`` when inferring for GOT5.5 :pull:`336`
* ``feat``: use model class attributes for file format and corrections :pull:`336`
* ``feat``: add option to select nodal corrections type :pull:`336`
* ``feat``: export database as ``dataclass`` :pull:`337`
* ``docs``: update getting started and ``README.rst`` :pull:`337`
* ``test``: add test for reading model database :pull:`337`
