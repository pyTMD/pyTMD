"""
test_ocean_harmonics.py (12/2026)
Verify the integration of ocean tides into spherical harmonics
"""

import numpy as np
import pytest
import xarray as xr

import pyTMD.solve
import pyTMD.spatial

# Earth parameters
A_AXIS = 6378136.3
FLAT = 1.0 / 298.257223563
GM = 3.986004418e14
G = 6.67430e-11
RHO_W = 1025.0

# global grids with a spacing of 1 degree
LONGITUDES = {
    "0 to 359": np.arange(0.0, 360.0),
    "0.5 to 359.5": np.arange(0.5, 360.0),
    "-0.5 to 358.5": np.arange(-0.5, 359.0),
    "-180 to 179": np.arange(-180.0, 180.0),
    "0 to 360": np.arange(0.0, 361.0),
    "-180 to 180": np.arange(-180.0, 181.0),
}
LATITUDES = {
    "cell centers": np.arange(-89.5, 90.0),
    "with poles": np.arange(-90.0, 91.0),
    "north to south": np.arange(90.0, -91.0, -1.0),
}


@pytest.mark.parametrize("x", LONGITUDES.values(), ids=LONGITUDES.keys())
@pytest.mark.parametrize("y", LATITUDES.values(), ids=LATITUDES.keys())
def test_uniform_height(x, y):
    """A uniform height only has a degree 0 term, equal to its total mass"""
    ds = xr.Dataset(
        {"m2": (("y", "x"), np.full((len(y), len(x)), 1j), {"units": "m"})},
        coords={"x": x, "y": y},
    )
    Ylms = pyTMD.solve.ocean_harmonics(ds, lmax=4, a_axis=A_AXIS, flat=FLAT)
    clm = Ylms.clm.sel(constituent="m2")
    slm = Ylms.slm.sel(constituent="m2")
    # mass of a 1 meter layer relative to the mass of the Earth
    radius = A_AXIS * (1.0 - FLAT) ** (1.0 / 3.0)
    expected = 4.0 * np.pi * radius**2 * RHO_W / (GM / G)
    np.testing.assert_allclose(clm.sel(l=0, m=0), 1j * expected, rtol=2e-4)
    # all other terms should be zero
    clm[0, 0] = 0.0
    np.testing.assert_allclose(clm, 0.0, atol=2e-4 * expected)
    np.testing.assert_allclose(slm, 0.0, atol=2e-4 * expected)
