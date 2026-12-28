"""
test_earth_orientation.py (12/2026)
Verify the diurnal and semidiurnal variations in earth rotation
against the tables of the IERS Conventions (2010)

UPDATE HISTORY:
    Written 12/2026
"""

import numpy as np
import pytest
import pyTMD.predict

# IERS Conventions (2010) tables 8.2a, 8.2b, 8.3a and 8.3b
# multiples of GMST + pi, l, lp, F, D and omega
# sine and cosine coefficients of:
#   xp (microarcseconds), yp (microarcseconds), UT1 (microseconds)
IERS = {
    "2q1": (1, -2, 0, -2, 0, -2, 0.3, 3.4, -3.4, 0.3, 1.03, -0.31),
    "sigma1": (1, 0, 0, -2, -2, -2, 0.5, 4.2, -4.1, 0.5, 1.19, -0.39),
    "q1": (1, -1, 0, -2, 0, -2, 6.2, 26.3, -26.3, 6.2, 5.12, -2.5),
    "rho1": (1, 1, 0, -2, -2, -2, 1.3, 5.0, -5.0, 1.3, 0.91, -0.47),
    "o1": (1, 0, 0, -2, 0, -2, 48.8, 132.9, -132.9, 48.8, 16.02, -12.07),
    "tau1": (1, 0, 0, 0, -2, 0, -0.7, -1.7, 1.7, -0.7, -0.19, 0.15),
    "m1": (1, -1, 0, 0, 0, 0, -4.5, -9.6, 9.6, -4.5, -0.86, 0.75),
    "chi1": (1, 1, 0, 0, -2, 0, -0.9, -1.8, 1.8, -0.9, -0.16, 0.14),
    "pi1": (1, 0, -1, -2, 2, -2, 1.5, 3.0, -3.0, 1.5, 0.31, -0.19),
    "p1": (1, 0, 0, -2, 2, -2, 26.1, 51.2, -51.2, 26.1, 5.51, -3.1),
    "s1": (1, 0, -1, 0, 0, 0, -0.6, -1.2, 1.2, -0.6, -0.13, 0.07),
    "k1": (1, 0, 0, 0, 0, 0, -77.5, -151.7, 151.7, -77.5, -17.62, 8.55),
    "psi1": (1, 0, 1, 0, 0, 0, -0.6, -1.2, 1.2, -0.6, -0.14, 0.06),
    "phi1": (1, 0, 0, 2, -2, 2, -1.1, -2.1, 2.1, -1.1, -0.27, 0.11),
    "theta1": (1, -1, 0, 0, 2, 0, -0.7, -1.4, 1.4, -0.7, -0.29, 0.04),
    "j1": (1, 1, 0, 0, 0, 0, -3.5, -7.3, 7.3, -3.5, -1.61, 0.19),
    "so1": (1, 0, 0, 0, 2, 0, -0.4, -1.1, 1.1, -0.4, -0.41, -0.01),
    "oo1": (1, 0, 0, 2, 0, 2, -1.1, -3.4, 3.4, -1.1, -1.44, -0.04),
    "ups1": (1, 1, 0, 2, 0, 2, 0.0, -0.6, 0.6, 0.0, -0.4, -0.02),
    "2n2": (2, -2, 0, -2, 0, -2, -6.1, -1.6, 3.1, 3.4, -0.64, -0.18),
    "mu2": (2, 0, 0, -2, -2, -2, -7.6, -2.0, 3.4, 4.2, -0.74, -0.22),
    "n2": (2, -1, 0, -2, 0, -2, -56.9, -12.9, 11.1, 32.9, -3.79, -1.56),
    "nu2": (2, 1, 0, -2, -2, -2, -11.0, -2.4, 1.9, 6.4, -0.7, -0.3),
    "m2": (2, 0, 0, -2, 0, -2, -330.2, -27.0, 37.6, 195.9, -16.19, -7.25),
    "lambda2": (2, -1, 0, -2, 2, -2, 2.5, -0.3, -0.4, -1.5, 0.11, 0.03),
    "l2": (2, 1, 0, -2, 0, -2, 9.4, -1.4, -1.9, -5.6, 0.42, 0.12),
    "t2": (2, 0, -1, -2, 2, -2, -8.5, 3.5, 3.3, 5.1, -0.44, -0.02),
    "s2": (2, 0, 0, -2, 2, -2, -144.1, 63.6, 59.2, 86.6, -7.55, -0.16),
    "r2": (2, 0, 1, -2, 2, -2, 1.2, -0.6, -0.5, -0.7, 0.06, 0.0),
    "k2": (2, 0, 0, 0, 0, 0, -38.5, 19.1, 17.7, 23.1, -2.1, 0.04),
}


@pytest.fixture(scope="module")
def prediction():
    """Predict hourly variations over 30 days"""
    MJD = 55197.0 + np.arange(0, 30, 1.0 / 24.0)
    return MJD, pyTMD.predict.earth_orientation(MJD - 48622.0)


@pytest.mark.parametrize("constituent", IERS.keys())
def test_iers_tables(prediction, constituent):
    """Compare each constituent with the IERS sine and cosine terms"""
    MJD, ds = prediction
    multiples = IERS[constituent][:6]
    coefficients = np.reshape(IERS[constituent][6:], (3, 2))
    # fundamental arguments from IERS Conventions (2010) in degrees
    T = (MJD - 51544.5) / 36525.0
    GMST = 280.46061838 + 360.98564736629 * (MJD - 51544.5)
    arguments = [
        GMST + 180.0,
        134.96340251 + 477198.8675605 * T,
        357.52910918 + 35999.0502911 * T,
        93.27209062 + 483202.0174577 * T,
        297.85019547 + 445267.1114469 * T,
        125.04455501 - 1934.1362619 * T,
    ]
    theta = np.radians(np.dot(multiples, arguments))
    # tolerances account for the rounding of the coefficients
    for var, (s, c), atol in zip(
        ["dX", "dY", "dUT"], coefficients, [0.3, 0.3, 0.03]
    ):
        expected = s * np.sin(theta) + c * np.cos(theta)
        predicted = 1e6 * ds[var].sel(constituent=constituent).values
        assert np.allclose(predicted, expected, rtol=0, atol=atol)
