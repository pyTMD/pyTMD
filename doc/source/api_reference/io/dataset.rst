====================
``pyTMD.io.dataset``
====================

``xarray`` extensions for tidal model data

`Source code`__

.. __: https://github.com/pyTMD/pyTMD/blob/main/pyTMD/io/dataset.py

General Attributes and Methods
==============================

.. autoclass:: pyTMD.io.dataset.DataTree
   :members:

.. autoclass:: pyTMD.io.dataset.Dataset
   :members:

.. autoclass:: pyTMD.io.dataset.DataArray
   :members:

.. autofunction:: pyTMD.io.dataset.combine_attrs

.. autofunction:: pyTMD.io.dataset.equivalent_attrs

.. autofunction:: pyTMD.io.dataset._longitude_model_range

.. autofunction:: pyTMD.io.dataset._shift_longitude_into

.. autofunction:: pyTMD.io.dataset._longitude_model_segments

.. autofunction:: pyTMD.io.dataset._crop_global_longitude

.. autofunction:: pyTMD.io.dataset.isel_bounds

.. autofunction:: pyTMD.io.dataset.register_datatree_subaccessor

.. autofunction:: pyTMD.io.dataset.register_dataset_subaccessor

.. autofunction:: pyTMD.io.dataset.register_dataarray_subaccessor

.. autofunction:: pyTMD.io.dataset.lazy_variable

.. autofunction:: pyTMD.io.dataset.meta_array

.. autofunction:: pyTMD.io.dataset.infer_dtype

.. autoclass:: pyTMD.io.dataset.LazyMapArray

.. autofunction:: pyTMD.io.dataset.lazy_map

.. autofunction:: pyTMD.io.dataset._transform

.. autofunction:: pyTMD.io.dataset._coords
