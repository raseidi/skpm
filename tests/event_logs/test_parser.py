"""XES parsing: attribute values are cast to the type the XES file declares.

A XES attribute's element name *is* its type (``<float key=... value=...>``),
so the parser can honour it instead of returning every column as a string.
"""

import pandas as pd
import pytest

from skpm.event_logs.parser import read_xes

XES = """<?xml version="1.0" encoding="UTF-8" ?>
<log xes.version="1.0" xmlns="http://www.xes-standard.org/">
  <trace>
    <string key="concept:name" value="c1"/>
    <float key="Amount" value="10.5"/>
    <int key="Priority" value="3"/>
    <event>
      <string key="concept:name" value="a"/>
      <date key="time:timestamp" value="2020-01-01T10:00:00.000+01:00"/>
      <float key="Cost" value="1.25"/>
      <int key="Count" value="7"/>
      <boolean key="Flag" value="true"/>
      <string key="Mixed" value="x"/>
    </event>
    <event>
      <string key="concept:name" value="b"/>
      <date key="time:timestamp" value="2020-01-01T12:30:00.000+01:00"/>
      <boolean key="Flag" value="false"/>
      <int key="Mixed" value="5"/>
    </event>
  </trace>
  <trace>
    <string key="concept:name" value="c2"/>
    <float key="Amount" value="3"/>
    <int key="Priority" value="1"/>
    <event>
      <string key="concept:name" value="a"/>
      <date key="time:timestamp" value="2020-01-02T09:00:00.000+00:00"/>
      <float key="Cost" value="2"/>
      <int key="Count" value="1"/>
      <boolean key="Flag" value="true"/>
    </event>
  </trace>
</log>
"""


@pytest.fixture(params=[None, 2], ids=["serial", "parallel"])
def log(request, tmp_path):
    path = tmp_path / "log.xes"
    path.write_text(XES)
    return read_xes(str(path), n_jobs=request.param)


def test_float_attribute_is_float(log):
    assert log["Cost"].dtype == "float64"
    assert log["Cost"].tolist()[0] == 1.25


def test_int_attribute_is_nullable_int(log):
    """Nullable, so an event lacking the attribute stays missing, not float."""
    assert log["Count"].dtype == "Int64"
    assert log["Count"].tolist()[0] == 7
    assert log["Count"].isna().sum() == 1


def test_boolean_attribute_is_nullable_boolean(log):
    assert log["Flag"].dtype == "boolean"
    assert log["Flag"].tolist() == [True, False, True]


def test_date_attribute_is_utc_datetime(log):
    ts = log["time:timestamp"]
    assert isinstance(ts.dtype, pd.DatetimeTZDtype)
    assert str(ts.dt.tz) == "UTC"
    assert ts.iloc[0] == pd.Timestamp("2020-01-01T09:00:00", tz="UTC")


def test_string_attribute_stays_string(log):
    assert log["concept:name"].tolist() == ["a", "b", "a"]
    assert log["concept:name"].dtype == object


def test_case_attributes_are_typed(log):
    assert log["case:Amount"].dtype == "float64"
    assert log["case:Priority"].dtype == "Int64"
    assert log["case:concept:name"].tolist() == ["c1", "c1", "c2"]


def test_key_declared_with_mixed_types_falls_back_to_string(log):
    assert log["Mixed"].dtype == object
    assert log["Mixed"].tolist()[:2] == ["x", "5"]
