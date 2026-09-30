import logging
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union
from urllib import request

import pandas as pd

from skpm.config import EventLogConfig, EventLogConfigMixin
from skpm.event_logs.parser import read_xes

#: Canonical index level names used everywhere in skpm. They are semantic
#: constants, independent of the configured column names — ``EventLogConfig``
#: governs how source columns are *named*, this constant governs how the
#: event-log shape is *addressed* once loaded.
EVENT_LOG_INDEX: Tuple[str, str, str] = ("case_id", "timestamp", "event_id")


def has_event_log_index(df: pd.DataFrame) -> bool:
    """Whether ``df`` already carries the canonical event-log MultiIndex."""
    return tuple(df.index.names) == EVENT_LOG_INDEX


#: Anything skpm accepts where an event log is expected: an :class:`EventLog`,
#: a flat DataFrame, or an already-canonical DataFrame. :func:`to_event_log`
#: turns any of them into the canonical frame.
LogLike = Union["EventLog", pd.DataFrame]


def to_event_log(
    log: LogLike,
    *,
    column_mapping: Optional[Mapping[str, str]] = None,
) -> pd.DataFrame:
    """Coerce an event log into the canonical MultiIndex shape.

    This is the **single coercion entry point** in skpm. Every public API
    that takes an event log routes through it, which is what lets all of
    them accept an :class:`EventLog`, a flat DataFrame, or an
    already-canonical DataFrame interchangeably.

    The result has a ``MultiIndex`` with levels ``(case_id, timestamp,
    event_id)`` and contains the remaining columns (activity, resource,
    case attributes, ...) as ordinary columns. ``case_id`` and
    ``timestamp`` are *moved* into the index — they no longer appear as
    columns.

    An :class:`EventLog` was already normalized on construction, so its
    frame is returned as-is; an already-canonical DataFrame is likewise
    returned unchanged (same object, not a copy). A flat DataFrame is
    promoted:

    1. Normalize column names via :meth:`EventLogConfig.normalize_columns`.
    2. Parse timestamps to UTC datetime.
    3. Sort by ``(case_id, timestamp)`` with a stable sort, which
       preserves original document order whenever timestamps tie.
    4. Assign ``event_id`` as a 0-based row counter, globally unique across
       the log (not restarted per case — for an event's position within its
       trace use :func:`trace_positions`).
    5. Set the ``(case_id, timestamp, event_id)`` MultiIndex.

    Parameters
    ----------
    log : EventLog or pandas.DataFrame
        An :class:`EventLog` (e.g. any ``skpm.event_logs`` loader), an
        already-canonical DataFrame, or a flat event log. A flat frame must
        contain at least the columns named by
        :data:`EventLogConfig.case_id`, :data:`EventLogConfig.timestamp`,
        and :data:`EventLogConfig.activity` (either under those names,
        or via ``column_mapping``).
    column_mapping : Mapping[str, str], optional
        Source-name → semantic-key mapping forwarded to
        :meth:`EventLogConfig.normalize_columns`. Only meaningful for a flat
        DataFrame; passing it with an :class:`EventLog` raises.

    Returns
    -------
    pandas.DataFrame
        DataFrame whose index is ``MultiIndex`` with names
        ``("case_id", "timestamp", "event_id")``.

    Raises
    ------
    ValueError
        If ``column_mapping`` is combined with an :class:`EventLog`, or if
        the given :class:`EventLog` holds no data.
    """
    if isinstance(log, EventLog):
        if column_mapping is not None:
            raise ValueError(
                "column_mapping cannot be applied to an EventLog: its "
                "columns were normalized when it was constructed. Pass the "
                "mapping at construction instead, e.g. "
                "EventLog(dataframe=..., column_mapping=...)."
            )
        if log.dataframe is None:
            raise ValueError(
                f"{type(log).__name__} holds no event log: it was "
                "constructed without a dataframe. Build it as "
                "EventLog(dataframe=<flat DataFrame>), or use one of the "
                "loaders in skpm.event_logs."
            )
        return log.dataframe

    if has_event_log_index(log):
        return log

    # Resolve source columns to the fixed canonical names (case_id, timestamp,
    # activity, resource). After this, columns are addressed by literal name.
    df = EventLogConfig.normalize_columns(log, mapping=column_mapping).copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, format="mixed", errors="coerce"
    )
    null_ts = df["timestamp"].isnull().sum()
    if null_ts:
        logging.warning("Failed to convert %d timestamps", null_ts)

    df = df.sort_values(by=["case_id", "timestamp"], kind="stable").reset_index(
        drop=True
    )
    df["event_id"] = df.index.values
    return df.set_index(list(EVENT_LOG_INDEX))


class EventLog(EventLogConfigMixin):
    """Base class for event log handling with common functionality.

    Every class that handles event logs should inherit from this class.
    It owns a pandas DataFrame whose index is the canonical event-log
    ``MultiIndex(case_id, timestamp, event_id)``. The loader normalizes
    column names and promotes the frame on construction; downstream
    estimators rely on this shape contract.

    Parameters
    ----------
    dataframe : pandas.DataFrame, optional
        Event log to load. The frame is normalized via
        :meth:`EventLogConfig.normalize_columns` and reshaped via
        :func:`to_event_log`.
    column_mapping : Mapping[str, str], optional
        Mapping from semantic key (``"case_id"``, ``"activity"``,
        ``"timestamp"``, ``"resource"``) to the source column name in
        ``dataframe``. Only used when the standard name is not already
        present in the DataFrame.
    """

    _dataframe: Optional[pd.DataFrame] = None

    def __init__(
        self,
        dataframe: Optional[pd.DataFrame] = None,
        column_mapping: Optional[Mapping[str, str]] = None,
    ):
        if dataframe is not None:
            dataframe = to_event_log(dataframe, column_mapping=column_mapping)
        self._dataframe = dataframe

    @property
    def dataframe(self) -> pd.DataFrame:
        """Get the event log DataFrame."""
        return self._dataframe

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics for the event log."""
        df = self.dataframe

        return {
            "n_cases": df.index.get_level_values(self.case_id).nunique(),
            "n_events": len(df),
            "n_activities": (
                df[self.activity].nunique()
                if self.activity in df.columns
                else "N/A"
            ),
        }

    def __repr__(self) -> str:
        """String representation of the BaseEventLog object."""
        if self.dataframe is None:
            return f"{self.__class__.__name__} (not loaded)"

        stats = self.get_summary_stats()

        lines = [
            f"{self.__class__.__name__}",
            f"    Cases: {stats['n_cases']:,}",
            f"    Events: {stats['n_events']:,}",
            f"    Activities: {stats['n_activities']:,}",
        ]

        return "\n".join(lines)


class TUEventLog(EventLog):
    """
    Class for downloading and managing 4TU repository data. This class
    should be subclassed for specific event logs. The data will be either
    downloaded from the 4TU repository or read from a default cached folder.

    Parameters
    ----------
    cache_folder : Union[str, Path], optional
        Folder to cache downloaded files (default is
        Path.home() / "skpm" / "event_logs"). Must be an existing directory
        when given; the per-log subfolder underneath it is created
        automatically. The default cache is created on demand, parents
        included, so a machine that has never run skpm works out of the box.
    default_file_format : str, optional
        Default file format for the event log (options: "parquet", "csv"; default is "parquet").
        Only parquet keeps the column types parsed from the XES file; a csv
        cache is read back as strings.
    force_download : bool, optional
        Discard any cached copy of this log and download it again, rewriting
        the cache (default is False). Use it to refresh a cache written by an
        older skpm version.
    Attributes
    ----------
    url : Optional[str]
        Remote URL to download the event log from (should be set in subclasses)
    cached_file_name : Path
        Name of the cached file (will be set based on class name and default file format)
    cache_folder : Path
        Folder where the event log file will be cached (default is Path.home() / "skpm" / "event_logs" / class name)
    file_name : Optional[str]
        Name of the file to download (should be set in subclasses)
    file_path : Path
        Path to the event log file (will be set based on file_name and cache_folder)
    _dataframe : Optional[pd.DataFrame]
        DataFrame containing the event log data (will be set after loading)
    _unbiased_split_params : Optional[Dict[str, Any]]
        Per-dataset constants for the unbiased split, set in subclasses that
        publish them. Read through the :attr:`unbiased_split_params` property,
        which validates and copies — subclasses must set the *private* name so
        they do not shadow it.
    """

    url: Optional[str] = None
    file_name: Optional[str] = None
    _unbiased_split_params: Optional[Dict[str, Any]] = None

    file_formats = {
        "parquet": ".parquet",
        "csv": ".csv",
    }

    def __init__(
        self,
        cache_folder: Union[str, Path] = None,
        default_file_format: str = "parquet",
        force_download: bool = False,
    ) -> None:
        self.default_file_format = self.file_formats.get(
            default_file_format, ".parquet"
        )

        if cache_folder is not None:
            cache_folder = Path(cache_folder)
            if not cache_folder.is_dir():
                raise ValueError(
                    f"cache_folder must be a directory: {cache_folder}"
                )
        self.cache_folder = (
            Path(cache_folder) / Path(self.__class__.__name__)
            if cache_folder
            else Path.home()
            / "skpm"
            / "event_logs"
            / Path(self.__class__.__name__)
        )

        self._ensure_data_loaded(force_download=force_download)

    def _ensure_data_loaded(self, force_download: bool = False) -> None:
        """Ensure data is downloaded and loaded."""
        if self._dataframe is not None:
            return

        self.cached_file_name = Path(self.__class__.__name__).with_suffix(
            self.default_file_format
        )
        cached_file = self.cache_folder / self.cached_file_name
        if force_download:
            # Leftover raw files would otherwise be parsed instead of fetched.
            for stale in (
                cached_file,
                *(self.cache_folder / f for f in self.file_name),
            ):
                stale.unlink(missing_ok=True)
        if not cached_file.exists():
            # parents=True: on a fresh machine none of ~/skpm/event_logs
            # exists yet, and a user-supplied cache_folder may be nested.
            self.cache_folder.mkdir(parents=True, exist_ok=True)
            self.file_path = []
            for file in self.file_name:
                self.file_path.append(self.cache_folder / file)  # xes file
        else:
            self.file_path = [cached_file]

        if not self.file_path[0].exists():
            self._download()

        df = self._read_log()
        if df is None or df.empty:
            raise ValueError(f"Failed to load data from {self.file_path}")

        super().__init__(dataframe=df)

    def _download(self) -> None:
        if not self.url or not self.file_name:
            raise ValueError("URL and file_name must be set for download")

        for ix, url in enumerate(self.url):
            with request.urlopen(request.Request(url)) as response:
                with open(self.file_path[ix], "wb") as fh:
                    while True:
                        chunk = response.read(1024 * 32)
                        if not chunk:
                            break
                        fh.write(chunk)

        if self.file_path[0].suffix == ".gz":
            self._extract_gz()

    def _read_log(self) -> pd.DataFrame:
        """Read event log from file with format detection."""
        df = pd.DataFrame()
        for ix, file_path in enumerate(self.file_path):
            if file_path.suffix == ".xes":
                log = read_xes(str(file_path))

                if len(self.file_path) > 1:
                    log["log_version"] = (
                        file_path.stem
                    )  # Add log version from file name
                df = pd.concat([df, log], ignore_index=True)

                # delete xes and save as pandas
                file_path.unlink()

                if ix == len(self.file_path) - 1:
                    file_path = self.cache_folder / self.cached_file_name
                    if self.default_file_format == ".parquet":
                        df.to_parquet(file_path, index=False)
                    elif self.default_file_format == ".csv":
                        df.to_csv(file_path, index=False)
                    else:
                        raise ValueError(
                            f"Unsupported format: {self.default_file_format}"
                        )

            elif file_path.suffix == ".parquet":
                log = pd.read_parquet(file_path)
                df = pd.concat([df, log], ignore_index=True)
            elif file_path.suffix == ".csv":
                log = pd.read_csv(file_path)
                df = pd.concat([df, log], ignore_index=True)
            else:
                raise ValueError(f"Unsupported file format: {file_path.suffix}")
        return df

    def _extract_gz(self):
        """Extracts a gz archive to a specific folder."""
        import gzip

        # The loop below rebinds self.file_path to the last extracted file,
        # so a second archive would be silently dropped.
        if len(self.file_path) > 1:
            raise NotImplementedError(
                f"{self.__class__.__name__} ships {len(self.file_path)} "
                "gzipped files; extraction supports only one .gz file per log."
            )

        for file_path in self.file_path:
            # self.file_path = a/b/c.xez.gz
            with gzip.open(file_path, "r") as r:
                with open(file_path.with_suffix(""), "wb") as w:
                    w.write(r.read())

            # self.file_path = a/b/c.xez
            old_file_path = file_path
            self.file_path = (file_path.with_suffix(""),)
            old_file_path.unlink()

    @property
    def unbiased_split_params(self) -> Dict[str, Any]:
        """Per-dataset parameters for the unbiased split, as a fresh dict.

        These are constants published with the benchmark (see
        :func:`skpm.event_logs.split.unbiased`), so only a loader can carry
        them. :func:`skpm.model_selection.train_test_split` reads them from
        here when given ``strategy="unbiased"``.

        A **copy** is returned: the backing value is a class attribute shared
        by every instance, so handing it out directly would let one caller
        edit the constants for the whole process.

        Raises
        ------
        ValueError
            If this log ships no unbiased parameters.
        """
        if self._unbiased_split_params is None:
            raise ValueError(
                f"Unbiased split not available for {self.__class__.__name__}: "
                f"it ships no published parameters. Pass max_days (and "
                f"optionally start_date / end_date) explicitly."
            )
        return dict(self._unbiased_split_params)


# --- public index accessors -------------------------------------------------
# Convenience for pulling the canonical index levels out of an event log,
# accepting either an EventLog or a (flat or canonical) DataFrame — coercion is
# delegated to to_event_log. Each returns a Series aligned to the event-log
# index.


def case_ids(log: LogLike) -> pd.Series:
    """Case id of each event, as a Series aligned to the event-log index."""
    df = to_event_log(log)
    return df.index.get_level_values("case_id").to_series(
        index=df.index, name="case_id"
    )


def timestamps(log: LogLike) -> pd.Series:
    """Timestamp of each event, as a Series aligned to the event-log index."""
    df = to_event_log(log)
    return df.index.get_level_values("timestamp").to_series(
        index=df.index, name="timestamp"
    )


def event_ids(log: LogLike) -> pd.Series:
    """Global per-event id of each event, aligned to the event-log index."""
    df = to_event_log(log)
    return df.index.get_level_values("event_id").to_series(
        index=df.index, name="event_id"
    )


def trace_positions(log: LogLike) -> pd.Series:
    """0-based position of each event within its case (trace position)."""
    df = to_event_log(log)
    return (
        df.groupby(level="case_id", sort=False, observed=True)
        .cumcount()
        .rename("trace_position")
    )
