"""The 4TU loaders' parquet cache.

Only the network download is substituted (by a subclass that writes a tiny
XES file locally), so parsing, caching and reloading run the production code.
"""

import pandas as pd

from skpm.event_logs.base import TUEventLog

XES = """<?xml version="1.0" encoding="UTF-8" ?>
<log xes.version="1.0" xmlns="http://www.xes-standard.org/">
  <trace>
    <string key="concept:name" value="c1"/>
    <float key="Amount" value="10.5"/>
    <event>
      <string key="concept:name" value="a"/>
      <date key="time:timestamp" value="2020-01-01T10:00:00.000+00:00"/>
      <int key="Count" value="7"/>
      <boolean key="Flag" value="true"/>
    </event>
    <event>
      <string key="concept:name" value="b"/>
      <date key="time:timestamp" value="2020-01-01T11:00:00.000+00:00"/>
      <int key="Count" value="2"/>
      <boolean key="Flag" value="false"/>
    </event>
  </trace>
</log>
"""


class LocalXesLog(TUEventLog):
    """A 4TU-style loader whose download step writes a local XES file."""

    url = ("local://no-network",)
    file_name = ("log.xes",)

    def _download(self) -> None:
        self.file_path[0].write_text(XES)


def test_typed_columns_survive_the_parquet_cache(tmp_path):
    """The second load reads the cache, not the XES — types must round-trip."""
    first = LocalXesLog(cache_folder=tmp_path)
    cached = LocalXesLog(cache_folder=tmp_path)

    assert (tmp_path / "LocalXesLog" / "LocalXesLog.parquet").exists()
    pd.testing.assert_frame_equal(cached.dataframe, first.dataframe)
    dtypes = cached.dataframe.dtypes
    assert dtypes["case:Amount"] == "float64"
    assert dtypes["Count"] == "Int64"
    assert dtypes["Flag"] == "boolean"
