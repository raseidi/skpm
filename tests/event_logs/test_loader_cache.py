"""The 4TU loaders' parquet cache.

Only the network download is substituted (by a subclass that writes a tiny
XES file locally), so parsing, caching and reloading run the production code.
"""

import pandas as pd
import pytest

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
    downloads = 0

    def _download(self) -> None:
        type(self).downloads += 1
        self.file_path[0].write_text(XES)


@pytest.fixture(autouse=True)
def reset_download_counter():
    LocalXesLog.downloads = 0


def _write_stale_cache(tmp_path):
    """Replace the cache with an all-string frame, as older skpm wrote it."""
    cache = tmp_path / "LocalXesLog" / "LocalXesLog.parquet"
    pd.read_parquet(cache).astype(str).to_parquet(cache, index=False)


def test_cache_is_reused_by_default(tmp_path):
    LocalXesLog(cache_folder=tmp_path)
    _write_stale_cache(tmp_path)

    log = LocalXesLog(cache_folder=tmp_path)

    assert LocalXesLog.downloads == 1
    assert log.dataframe["Count"].dtype == object


def test_force_download_replaces_the_cache(tmp_path):
    LocalXesLog(cache_folder=tmp_path)
    _write_stale_cache(tmp_path)

    log = LocalXesLog(cache_folder=tmp_path, force_download=True)

    assert LocalXesLog.downloads == 2
    assert log.dataframe["Count"].dtype == "Int64"
    # The rewritten cache serves the next, default load.
    assert (
        LocalXesLog(cache_folder=tmp_path).dataframe["Count"].dtype == "Int64"
    )
    assert LocalXesLog.downloads == 2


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


class LocalMultiGzLog(TUEventLog):
    """A loader shipping two gzipped XES files, which extraction can't handle."""

    url = ("local://a", "local://b")
    file_name = ("a.xes.gz", "b.xes.gz")

    def _download(self) -> None:
        import gzip

        for path in self.file_path:
            with gzip.open(path, "wt") as fh:
                fh.write(XES)
        self._extract_gz()


def test_extracting_several_gz_files_raises(tmp_path):
    with pytest.raises(NotImplementedError, match="one .gz file"):
        LocalMultiGzLog(cache_folder=tmp_path)
