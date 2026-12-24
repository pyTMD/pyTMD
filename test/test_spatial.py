#!/usr/bin/env python
"""
test_spatial.py (11/2020)
Verify spatial operations
"""

import pytest
import numpy as np
import pyTMD.spatial


# PURPOSE: test the data type function
def test_data_type():
    # test trajectory type
    exp = "trajectory"
    # number of data points
    npts = 30
    ntime = 30
    x = np.random.rand(npts)
    y = np.random.rand(npts)
    t = np.random.rand(ntime)
    obs = pyTMD.spatial.data_type(x, y, t)
    assert obs == exp
    # test grid type
    exp = "grid"
    xgrid, ygrid = np.meshgrid(x, y)
    obs = pyTMD.spatial.data_type(xgrid, ygrid, t)
    assert obs == exp
    # test grid type with spatial dimensions
    exp = "grid"
    nx = 30
    ny = 20
    ntime = 10
    x = np.random.rand(nx)
    y = np.random.rand(ny)
    t = np.random.rand(ntime)
    xgrid, ygrid = np.meshgrid(x, y)
    obs = pyTMD.spatial.data_type(xgrid, ygrid, t)
    assert obs == exp
    # test time series type
    exp = "time series"
    # number of data points
    npts = 1
    ntime = 1
    x = np.random.rand(npts)
    y = np.random.rand(npts)
    t = np.random.rand(ntime)
    obs = pyTMD.spatial.data_type(x, y, t)
    assert obs == exp
    # test catch for unknown data type
    msg = "Unknown data type"
    # number of data points
    npts = 30
    ntime = 10
    x = np.random.rand(npts)
    y = np.random.rand(npts)
    t = np.random.rand(ntime)
    with pytest.raises(ValueError, match=msg):
        pyTMD.spatial.data_type(x, y, t)


# PURPOSE: test ellipsoidal parameters within spatial module
def test_ellipsoid_parameters():
    assert pyTMD.spatial._wgs84.a_axis == 6378137.0
    assert pyTMD.spatial._wgs84.flat == (1.0 / 298.257223563)


# PURPOSE: test ellipsoid conversion
def test_convert_ellipsoid():
    # semimajor axis (a) and flattening (f) for TP and WGS84 ellipsoids
    atop, ftop = (6378136.3, 1.0 / 298.257)
    awgs, fwgs = (6378137.0, 1.0 / 298.257223563)
    # create latitude and height array in WGS84
    lat_WGS84 = 90.0 - np.arange(181, dtype=np.float64)
    elev_WGS84 = 3000.0 + np.zeros((181), dtype=np.float64)
    # convert from WGS84 to Topex/Poseidon Ellipsoids
    lat_TPX, elev_TPX = pyTMD.spatial.convert_ellipsoid(
        lat_WGS84, elev_WGS84, awgs, fwgs, atop, ftop, eps=1e-12, itmax=10
    )
    # check minimum and maximum are expected from NSIDC IDL program
    # ftp://ftp.nsidc.org/DATASETS/icesat/tools/idl/ellipsoid/test_ce.pro
    minlat = np.min(lat_TPX - lat_WGS84)
    maxlat = np.max(lat_TPX - lat_WGS84)
    explat = [-1.2305653e-7, 1.2305653e-7]
    minelev = 100.0 * np.min(elev_TPX - elev_WGS84)
    maxelev = 100.0 * np.max(elev_TPX - elev_WGS84)
    expelev = [70.000000, 71.368200]
    assert np.allclose([minlat, maxlat], explat)
    assert np.allclose([minelev, maxelev], expelev)
    # convert back from Topex/Poseidon to WGS84 Ellipsoids
    phi_WGS84, h_WGS84 = pyTMD.spatial.convert_ellipsoid(
        lat_TPX, elev_TPX, atop, ftop, awgs, fwgs, eps=1e-12, itmax=10
    )
    # check minimum and maximum are expected from NSIDC IDL program
    # ftp://ftp.nsidc.org/DATASETS/icesat/tools/idl/ellipsoid/test_ce.pro
    minlatdel = np.min(phi_WGS84 - lat_WGS84)
    maxlatdel = np.max(phi_WGS84 - lat_WGS84)
    explatdel = [-2.1316282e-14, 2.1316282e-14]
    minelevdel = 100.0 * np.min(h_WGS84 - elev_WGS84)
    maxelevdel = 100.0 * np.max(h_WGS84 - elev_WGS84)
    expelevdel = [-1.3287718e-7, 1.6830199e-7]
    assert np.allclose([minlatdel, maxlatdel], explatdel)
    assert np.allclose([minelevdel, maxelevdel], expelevdel, atol=1e-5)


# PURPOSE: verify cartesian to geodetic conversions
def test_convert_geodetic():
    # choose a random set of locations
    latitude = -90.0 + 180.0 * np.random.rand(100)
    longitude = -180.0 + 360.0 * np.random.rand(100)
    height = 2000.0 * np.random.rand(100)
    # ellipsoidal parameters
    a_axis = pyTMD.spatial._wgs84.a_axis
    flat = pyTMD.spatial._wgs84.flat
    # convert to cartesian coordinates
    x, y, z = pyTMD.spatial.to_cartesian(
        longitude, latitude, h=height, a_axis=a_axis, flat=flat
    )
    # convert back to geodetic coordinates
    ln1, lt1, h1 = pyTMD.spatial.to_geodetic(
        x, y, z, a_axis=a_axis, flat=flat, method="moritz"
    )
    ln2, lt2, h2 = pyTMD.spatial.to_geodetic(
        x, y, z, a_axis=a_axis, flat=flat, method="bowring"
    )
    ln3, lt3, h3 = pyTMD.spatial.to_geodetic(
        x, y, z, a_axis=a_axis, flat=flat, method="zhu"
    )
    # validate outputs for Moritz iterative method
    assert np.allclose(longitude, ln1)
    assert np.allclose(latitude, lt1)
    assert np.allclose(height, h1)
    # validate outputs for Bowring iterative method
    assert np.allclose(longitude, ln2)
    assert np.allclose(latitude, lt2)
    assert np.allclose(height, h2)
    # validate outputs for Zhu closed-form method
    assert np.allclose(longitude, ln3)
    assert np.allclose(latitude, lt3)
    assert np.allclose(height, h3)


# PURPOSE: verify closed-form conversions with points at the poles
def test_convert_geodetic_poles():
    # locations with one point at each pole
    longitude = np.array([0.0, 30.0, 0.0, -120.0])
    latitude = np.array([90.0, 45.0, -90.0, -30.0])
    height = np.array([10.0, 100.0, 20.0, 50.0])
    x, y, z = pyTMD.spatial.to_cartesian(longitude, latitude, h=height)
    # place the polar points exactly on the rotation axis
    x[[0, 2]] = 0.0
    y[[0, 2]] = 0.0
    ln, lt, h = pyTMD.spatial.to_geodetic(x, y, z, method="zhu")
    assert np.allclose(longitude, ln)
    assert np.allclose(latitude, lt)
    assert np.allclose(height, h)


# PURPOSE: verify closed-form conversions where m and n are nearly equal
@pytest.mark.parametrize("height", [-500.0, 0.0, 1000.0])
def test_convert_geodetic_zhu_mid_latitudes(height):
    # latitudes around +/-45.29 degrees where m ~ n
    latitude = np.concatenate([np.linspace(45.28, 45.30, 20001), [-45.2886]])
    longitude = np.zeros_like(latitude)
    h = np.full_like(latitude, height)
    x, y, z = pyTMD.spatial.to_cartesian(longitude, latitude, h=h)
    ln, lt, h3 = pyTMD.spatial.to_geodetic(x, y, z, method="zhu")
    assert np.all(np.isfinite(lt)) and np.all(np.isfinite(h3))
    assert np.allclose(latitude, lt, rtol=0.0, atol=1e-10)
    assert np.allclose(h, h3, rtol=0.0, atol=1e-6)


# PURPOSE: verify Bowring conversions for points on the polar axis
def test_convert_geodetic_polar_axis():
    # one point at each pole and two points away from the poles
    longitude = np.array([0.0, 30.0, 0.0, -120.0])
    latitude = np.array([90.0, 45.0, -90.0, -30.0])
    height = np.array([10.0, 100.0, 20.0, 50.0])
    x, y, z = pyTMD.spatial.to_cartesian(longitude, latitude, h=height)
    # place the polar points exactly on the rotation axis
    x[[0, 2]] = 0.0
    y[[0, 2]] = 0.0
    ln, lt, h = pyTMD.spatial.to_geodetic(x, y, z, method="bowring")
    assert np.allclose(longitude, ln)
    assert np.allclose(latitude, lt)
    assert np.allclose(height, h)


# PURPOSE: test calculation of geocentric latitudes
def test_geocentric_latitude():
    # WGS84 ellipsoidal parameters
    a_axis = 6378137.0
    flat = 1.0 / 298.257223563
    # square of the eccentricity of the ellipsoid
    ecc2 = 2.0 * flat - flat**2
    # first numerical eccentricity
    ecc1 = np.sqrt(ecc2 * a_axis**2) / a_axis
    # latitude and longitude arrays for testing
    lat = 90.0 - np.arange(181, dtype=np.float64)
    lon = np.zeros((181), dtype=np.float64)
    # calculate geocentric latitudes
    test = pyTMD.spatial.geocentric_latitude(lat, flat=flat)
    # validate against Cartesian coordinate method
    # geodetic latitude in radians
    latitude_geodetic_rad = np.radians(lat)
    # prime vertical radius of curvature
    N = a_axis / np.sqrt(1.0 - ecc1**2.0 * np.sin(latitude_geodetic_rad) ** 2.0)
    # calculate X, Y and Z from geodetic latitude and longitude
    X = N * np.cos(latitude_geodetic_rad) * np.cos(np.radians(lon))
    Y = N * np.cos(latitude_geodetic_rad) * np.sin(np.radians(lon))
    Z = (N * (1.0 - ecc1**2.0)) * np.sin(latitude_geodetic_rad)
    # calculate geocentric latitude and convert to degrees
    validation = np.degrees(np.arctan(Z / np.sqrt(X**2.0 + Y**2.0)))
    # validate outputs
    assert np.allclose(test, validation, atol=1e-5)
    # validate against Cartesian coordinate method from function
    x, y, z = pyTMD.spatial.to_cartesian(lon, lat, a_axis=a_axis, flat=flat)
    # calculate geocentric latitude and convert to degrees
    validation = np.degrees(np.arctan(z / np.sqrt(x**2.0 + y**2.0)))
    # validate outputs
    assert np.allclose(test, validation, atol=1e-5)
    # compare against a different transformation
    theta = np.arctan2(
        (1.0 - ecc2) * np.sin(latitude_geodetic_rad),
        np.cos(latitude_geodetic_rad),
    )
    # validate outputs
    assert np.allclose(test, np.degrees(theta), atol=1e-5)
    assert np.allclose(np.degrees(theta), validation, atol=1e-5)


# PURPOSE: test wrap longitudes
def test_wrap_longitudes():
    # number of data points
    lon = np.arange(360)
    obs = pyTMD.spatial.wrap_longitudes(lon)
    # expected wrapped longitudes
    exp = np.zeros((360))
    exp[:181] = np.arange(181)
    exp[181:] = np.arange(-179, 0)
    assert np.allclose(obs, exp)


# PURPOSE: test the conversion of degrees to DMS
def test_degrees_to_DMS():
    # test a range of angles
    d = np.array([180.0, -180.0, 180.75, -180.75, 180.755, -180.755])
    degs, mins, secs = pyTMD.spatial.to_dms(d)
    expdeg = np.array([180, -180, 180, -180, 180, -180])
    expmin = np.array([0, 0, 45, 45, 45, 45])
    expsec = np.array([0, 0, 0, 0, 18, 18])
    assert np.all(degs == expdeg)
    assert np.all(mins == expmin)
    assert np.all(secs == expsec)


# PURPOSE: test the conversion of DMS to degrees
def test_DMS_to_degrees():
    # test a range of angles
    degs = np.array([180, -180, 180, -180, 180, -180])
    mins = np.array([0, 0, 45, 45, 45, 45])
    secs = np.array([0, 0, 0, 0, 18, 18])
    d = pyTMD.spatial.from_dms(degs, mins, secs)
    expd = np.array([180.0, -180.0, 180.75, -180.75, 180.755, -180.755])
    assert np.all(d == expd)


# PURPOSE: test the conversion of DMS to degrees using signed angles
def test_signed_DMS_to_degrees():
    # test a range of angles
    degs = np.array([-0.0, 0.0])
    mins = np.array([45, 45])
    secs = np.array([0, 0])
    d = pyTMD.spatial.from_dms(degs, mins, secs)
    expd = np.array([-0.75, 0.75])
    assert np.all(d == expd)
    # switch to using sign argument
    degs = np.array([0.0, 0.0])
    sign = np.array([-1, 1])
    d = pyTMD.spatial.from_dms(degs, mins, secs, sign=sign)
    assert np.all(d == expd)


# PURPOSE: test the conversion of ECEF to ENU coordinates
def test_ECEF_to_ENU():
    Xexp, Yexp, Zexp = (3771793.968, 140253.342, 5124304.349)
    Eexp, Nexp, Uexp = (8534.192304843, 90086.3793375129, -569.0841634049)
    lon0, lat0 = (2.0, 53.0)
    E, N, U = pyTMD.spatial.to_ENU(Xexp, Yexp, Zexp, lon0=lon0, lat0=lat0)
    assert np.isclose(E, Eexp)
    assert np.isclose(N, Nexp)
    assert np.isclose(U, Uexp)
    X, Y, Z = pyTMD.spatial.from_ENU(E, N, U, lon0=lon0, lat0=lat0)
    assert np.isclose(X, Xexp)
    assert np.isclose(Y, Yexp)
    assert np.isclose(Z, Zexp)


# PURPOSE: test the conversion of ECEF to celestial horizontal coordinates
def test_ECEF_to_horizontal():
    # US Naval Observatory (USNO)
    lon0 = -77.0669
    lat0 = 38.9215
    h0 = 92.0
    # solar ephemerides at J2000
    SX = 1.353631936e11
    SY = 1.938584775e9
    SZ = -5.755477511e10
    # lunar ephemerides at J2000
    LX = 2.09322658e8
    LY = -3.35161630e8
    LZ = -7.60803221e7
    # convert from ECEF to east-north-up (ENU) coordinates
    SE, SN, SU = pyTMD.spatial.to_ENU(SX, SY, SZ, lon0=lon0, lat0=lat0, h0=h0)
    LE, LN, LU = pyTMD.spatial.to_ENU(LX, LY, LZ, lon0=lon0, lat0=lat0, h0=h0)
    # convert from ENU to horizontal coordinates
    salt, saz, sdist = pyTMD.spatial.to_horizontal(SE, SN, SU)
    lalt, laz, ldist = pyTMD.spatial.to_horizontal(LE, LN, LU)
    # calculate zenith angle from ECEF coordinates
    solar_zenith = pyTMD.spatial.to_zenith(
        SX, SY, SZ, lon0=lon0, lat0=lat0, h0=h0
    )
    lunar_zenith = pyTMD.spatial.to_zenith(
        LX, LY, LZ, lon0=lon0, lat0=lat0, h0=h0
    )
    # check solar azimuth and elevation
    assert np.isclose(salt, -5.486, atol=0.001)
    assert np.isclose(saz, 115.320, atol=0.001)
    # check lunar azimuth and elevation
    assert np.isclose(lalt, 36.381, atol=0.001)
    assert np.isclose(laz, 156.297, atol=0.001)
    # check solar and lunar zenith angles
    assert np.isclose(solar_zenith, 95.486, atol=0.001)
    assert np.isclose(lunar_zenith, 53.619, atol=0.001)
    # verify relation between altitudes and zenith angles
    assert solar_zenith == (90.0 - salt)
    assert lunar_zenith == (90.0 - lalt)


# PURPOSE: test polar stereographic scaling factors
def test_polar_scaling():
    # latitude values from Table 24 of Snyder (1982)
    lat = 90 - np.arange(31)
    # expected k scaling factors from Snyder
    # these are the inverse of the functional outputs
    expected = np.array(
        [
            1.000000,
            1.000076,
            1.000305,
            1.000686,
            1.001219,
            1.001906,
            1.002746,
            1.003741,
            1.004889,
            1.006193,
            1.007653,
            1.009270,
            1.011045,
            1.012979,
            1.015073,
            1.017328,
            1.019746,
            1.022329,
            1.025077,
            1.027993,
            1.031078,
            1.034335,
            1.037765,
            1.041370,
            1.045154,
            1.049117,
            1.053264,
            1.057595,
            1.062115,
            1.066826,
            1.071732,
        ]
    )
    # calculate distance scaling factors
    test = pyTMD.spatial.scale_factors(
        lat, reference_latitude=90.0, metric="distance"
    )
    assert np.allclose(1.0 / test, expected)
    # calculate area scaling factors
    test = pyTMD.spatial.scale_factors(
        lat, reference_latitude=90.0, metric="area"
    )
    assert np.allclose(1.0 / test, expected**2)


# PURPOSE: test polar stereographic area scaling factors
def test_area_scaling():
    lat = 90 - np.arange(31)
    expected = np.array(
        [
            [1.05677017, 1.06312303],
            [1.05660922, 1.06296111],
            [1.05612651, 1.06247550],
            [1.05532241, 1.06166657],
            [1.05419754, 1.06053493],
            [1.05275277, 1.05908147],
            [1.05098921, 1.05730732],
            [1.04890823, 1.05521383],
            [1.04651144, 1.05280263],
            [1.04380069, 1.05007558],
            [1.04077805, 1.04703477],
            [1.03744586, 1.04368255],
            [1.03380669, 1.04002150],
            [1.02986332, 1.03605443],
            [1.02561878, 1.03178437],
            [1.02107633, 1.02721461],
            [1.01623942, 1.02234862],
            [1.01111176, 1.01719014],
            [1.00569725, 1.01174308],
            [1.00000000, 1.00601158],
            [0.99402434, 1.00000000],
            [0.98777480, 0.99371288],
            [0.98125608, 0.98715498],
            [0.97447310, 0.98033122],
            [0.96743096, 0.97324675],
            [0.96013493, 0.96590686],
            [0.95259046, 0.95831704],
            [0.94480318, 0.95048294],
            [0.93677886, 0.94241038],
            [0.92852344, 0.93410533],
            [0.92004302, 0.92557393],
        ]
    )
    # calculate area scaling factors for EPSG:3031
    test = pyTMD.spatial.scale_factors(-lat, reference_latitude=-71.0)
    assert np.allclose(test, expected[:, 0])
    # calculate area scaling factors for EPSG:3413
    test = pyTMD.spatial.scale_factors(lat, reference_latitude=70.0)
    assert np.allclose(test, expected[:, 1])
