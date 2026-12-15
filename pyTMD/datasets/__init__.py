"""
Utility functions for downloading or subsetting tidal data
"""

from .fetch_arcticdata import fetch_arcticdata
from .fetch_aviso_fes import fetch_aviso_fes
from .fetch_box_tpxo import fetch_box_tpxo
from .fetch_database import fetch_database
from .fetch_gsfc_got import fetch_gsfc_got
from .fetch_iers_opole import fetch_iers_opole
from .fetch_jpl_ssd import fetch_jpl_ssd
from .fetch_test_data import fetch_test_data, _figshare, _zenodo
from .fetch_usap_cats import fetch_usap_cats
from .reduce_otis import reduce_otis


# create fetch class to group fetching functions
class fetch:
    arcticdata = staticmethod(fetch_arcticdata)
    aviso_fes = staticmethod(fetch_aviso_fes)
    box_tpxo = staticmethod(fetch_box_tpxo)
    database = staticmethod(fetch_database)
    gsfc_got = staticmethod(fetch_gsfc_got)
    iers_opole = staticmethod(fetch_iers_opole)
    jpl_ssd = staticmethod(fetch_jpl_ssd)
    test_data = staticmethod(fetch_test_data)
    usap_cats = staticmethod(fetch_usap_cats)
