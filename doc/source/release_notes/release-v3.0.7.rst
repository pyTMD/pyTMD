.. _release-v3.0.7:

================
:release:`3.0.7`
================

* ``docs``: clean up notebooks and drop duplicate content :pull:`563`
* ``refactor``: parallel outputs from ``earth_orientation`` and ``length_of_day`` :pull:`564`
* ``refactor``: use ``xarray`` dot product for calculating constituent phases :pull:`564`
* ``docs``: include long-period length of day in time background :pull:`564`
* ``docs``: add tutorials repo to resources :pull:`565`
* ``docs``: add tutorial link in examples :pull:`565`
* ``docs``: update license for `PEP-0639 <https://peps.python.org/pep-0639/#add-license-expression-field>`_ :pull:`565`
* ``chore``: bump ``setuptools`` to ``v77`` :pull:`565`
* ``refactor``: ``RUFF`` ``UP034`` remove extra parentheses :pull:`567`
* ``ci``: only upload artifacts from main repo PRs :pull:`568`
* ``docs``: more docstring changes for uniformity :pull:`568`
* ``feat``: add function to calculate high and low peaks :pull:`568`
* ``feat``: add function to try to convert units to be ``pint`` friendly :pull:`568`
* ``feat``: add ``query`` and ``path`` functions to ``URL`` class :pull:`569`
* ``test``: added cleanup options to ``model`` tests :pull:`569`
* ``docs``: use ``:py:func:`` instead of ``:func:`` :pull:`569`
* ``docs``: update docstrings in ``model.py`` :pull:`570`
* ``ci``: drop monthly scheduled check for python requests :pull:`570`
* ``feat``: can use ``from_ftp`` within ``URL`` class :pull:`571`
* ``feat``: added some ``s3`` capabilities for getting the bucket name and key :pull:`571`
* ``feat``: add more features to utilities :pull:`571`
* ``docs``: change width of tables :pull:`572`
* ``fix``: added ``include_algorithm`` option to ``get_hash`` function :pull:`572`
* ``test``: check new ``include_algorithm`` option :pull:`572`
* ``refactor``: minor change to provider logging :pull:`572`
* ``feat``: added ``lineage`` attributes to save model filename(s) :pull:`573`
* ``feat``: added ``combine_attrs`` to merge conflicts into a list :pull:`573`
* ``feat``: updated scale factors to add another pole case :pull:`573`
* ``test``: added polar stereo scaling tests :pull:`573`
* ``docs``: add ``pyfes`` to ``README.md`` :pull:`573`
* ``docs``: update infer minor docstring to add ``pyfes`` :pull:`573`
* ``refactor``: use ``np.hypot`` in magnitude calculations :pull:`573`
* ``refactor``: deprecate minor and arguments table :pull:`573`
* ``docs``: add ``pyfes`` to references in ``CITATION.cff`` :pull:`574`
* ``fix``: extra parentheses in one ``hypot`` instance :pull:`574`
* ``feat``: add ``symlink`` function :pull:`575`
* ``docs``: reorder sections in ``README.md`` :pull:`575`
