#!/usr/bin/env python
u"""
test_noaa_queries.py (07/2025)
Verify NOAA webservices API query functions

PYTHON DEPENDENCIES:
    pandas: Python Data Analysis Library
        https://pandas.pydata.org

UPDATE HISTORY:
    Updated 04/2026: add check for latitude and longiude columns
    Updated 01/2026: xfail tests on HTTPError exceptions
    Updated 11/2025: added test for pandas dataframe accessor
        added test for xarray dataset conversion
    Written 07/2025
"""
import pytest
import pyTMD.io.NOAA
import numpy as np

def test_noaa_stations():
    """Test NOAA station information retrieval
    """
    api = 'tidepredictionstations'
    xpath = pyTMD.io.NOAA._xpaths[api]
    # attempt to get list of tide prediction stations
    url, namespaces = pyTMD.io.NOAA.build_query(api)
    # build stylesheet for flattening XML query results
    stylesheet = pyTMD.io.NOAA.build_stylesheet(namespaces)
    try:
        stations = pyTMD.io.NOAA.from_xml(url, xpath=xpath,
            namespaces=namespaces, stylesheet=stylesheet)
    except pyTMD.utilities.urllib2.URLError as exc:
        pytest.xfail(str(exc.reason))
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    except ValueError as exc:
        pytest.xfail(exc)
    # check that latitude and longitude columns are in list
    expected_columns = ['ID', 'lat', 'long', 'name']
    assert sorted(stations.columns.tolist()) == expected_columns
    # check that station indicator is in list
    assert '9410230' in stations['ID'].values
    # try from wrapper function
    try:
        df = pyTMD.io.NOAA.prediction_stations(active_only=False)
    except pyTMD.utilities.urllib2.URLError as exc:
        pytest.xfail(str(exc.reason))
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    # check that latitude and longitude columns are in list
    # note that the name is the index and not an available column
    expected_columns = ['ID', 'lat', 'long']
    assert sorted(df.columns.tolist()) == expected_columns

def test_noaa_active_stations():
    """Test NOAA active station information retrieval
    """
    api = 'activestations'
    xpath = pyTMD.io.NOAA._xpaths[api]
    # attempt to get list of active stations
    url, namespaces = pyTMD.io.NOAA.build_query(api)
    # build stylesheet for flattening XML query results
    stylesheet = pyTMD.io.NOAA.build_stylesheet(namespaces)
    try:
        stations = pyTMD.io.NOAA.from_xml(url, xpath=xpath,
            namespaces=namespaces, stylesheet=stylesheet)
    except pyTMD.utilities.urllib2.URLError as exc:
        pytest.xfail(str(exc.reason))
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    except ValueError as exc:
        pytest.xfail(exc)
    # check that latitude and longitude columns are in list
    expected_columns = ['ID', 'date_established', 'lat', 'long',
        'name', 'parameter', 'state']
    assert sorted(stations.columns.tolist()) == expected_columns
    # try from wrapper function
    try:
        df = pyTMD.io.NOAA.active_stations()
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    # check that latitude and longitude columns are in list
    # note that the name is the index and not an available column
    expected_columns = ['ID', 'date_established', 'lat', 'long', 'state']
    assert sorted(df.columns.tolist()) == expected_columns

def test_noaa_harmonic_constituents():
    """Test NOAA harmonic constituents retrieval
    """
    # set query parameters
    station_id = '9410230'
    unit = 0
    timeZone = 0
    # get harmonic constituents for station
    api = 'harmonicconstituents'
    xpath = pyTMD.io.NOAA._xpaths[api]
    # attempt to get list of harmonic constituents
    url, namespaces = pyTMD.io.NOAA.build_query(api,
        stationId=station_id, unit=unit, timeZone=timeZone)
    try:
        hcons = pyTMD.io.NOAA.from_xml(url, xpath=xpath,
            namespaces=namespaces).set_index('constNum')
    except pyTMD.utilities.urllib2.URLError as exc:
        pytest.xfail(str(exc.reason))
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    except ValueError as exc:
        pytest.xfail(exc)
    # check if the values match expected
    expected_columns = ['amplitude', 'name', 'phase', 'speed']
    assert sorted(hcons.columns.tolist()) == expected_columns
    assert 'M2' in hcons['name'].values
    # get dataframe using wrapper function
    df = pyTMD.io.NOAA.harmonic_constituents(stationId=station_id)
    # convert to dataset
    ds = df.tmd.to_dataset()
    # check if the values match expected
    assert 'm2' in df['constituent'].values
    # check if the values match between queries
    for i, row in df.iterrows():
        assert row['amplitude'] == hcons.loc[i, 'amplitude']
        assert row['phase'] == hcons.loc[i, 'phase']
        assert row['speed'] == hcons.loc[i, 'speed']
        # get constituent
        c = row['constituent']
        # compare dataset values
        assert np.isclose(ds[c].tmd.amplitude, row['amplitude'])
        assert np.isclose(ds[c].tmd.phase, row['phase'])

def test_noaa_water_level():
    """Test NOAA water level data retrieval
    """
    # set query parameters
    station_id = '9410230'
    unit = 0
    timeZone = 0
    startdate = '20200101'
    enddate = '20200101'
    datum = 'MSL'
    # get water levels for station and date range
    api = 'waterlevelverifiedhourly'
    xpath = pyTMD.io.NOAA._xpaths[api]
    # attempt to get the water level data 
    url, namespaces = pyTMD.io.NOAA.build_query(api,
        stationId=station_id, unit=unit, timeZone=timeZone,
        beginDate=startdate, endDate=enddate, datum=datum)
    try:
        wlevel = pyTMD.io.NOAA.from_xml(url, xpath=xpath,
            namespaces=namespaces, parse_dates=['timeStamp'])
    except pyTMD.utilities.urllib2.URLError as exc:
        pytest.xfail(str(exc.reason))
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    except ValueError as exc:
        pytest.xfail(exc)
    expected_columns = sorted(['timeStamp', 'WL', 'sigma', 'I', 'L'])
    expected_WL = np.array([-0.2, -0.438, -0.571, -0.65, -0.589,
        -0.447, -0.278, -0.026, 0.159, 0.28, 0.341, 0.299, 0.246,
        0.162, 0.078, 0.06, 0.08, 0.147, 0.231, 0.305, 0.354,
        0.379, 0.298, 0.154])
    # check if the values match expected
    assert sorted(wlevel.columns.tolist()) == expected_columns
    assert wlevel['timeStamp'][0] == np.datetime64('2020-01-01')
    assert np.allclose(wlevel['WL'].values, expected_WL)
    # attempt to get dataframe using wrapper function
    try:
        df = pyTMD.io.NOAA.water_level(api, stationId=station_id,
            beginDate=startdate, endDate=enddate)
    except pyTMD.utilities.urllib2.URLError as exc:
        pytest.xfail(str(exc.reason))
    except pyTMD.utilities.urllib2.HTTPError as exc:
        pytest.xfail(str(exc.reason))
    except ValueError as exc:
        pytest.xfail(exc)
    # check if the values match expected
    assert sorted(df.columns.tolist()) == expected_columns
    assert df['timeStamp'][0] == np.datetime64('2020-01-01')
    assert np.allclose(df['WL'].values, expected_WL)
    # check if the values match between queries
    for i, row in df.iterrows():
        assert row['timeStamp'] == wlevel.loc[i, 'timeStamp']
        assert row['WL'] == wlevel.loc[i, 'WL']
        assert row['sigma'] == wlevel.loc[i, 'sigma']
        assert row['I'] == wlevel.loc[i, 'I']
        assert row['L'] == wlevel.loc[i, 'L']
