from lxml import etree
from itertools import chain
from joblib import Parallel, delayed
from typing import Generator, Optional
import pandas as pd


class Event(dict):
    pass


class TagXES:
    # attributes
    STRING: str = "string"
    DATE: str = "date"
    FLOAT: str = "float"
    BOOLEAN: str = "boolean"
    INT: str = "int"

    # elements
    EVENT: str = "event"
    TRACE: str = "trace"

    _DTYPES: tuple = (STRING, DATE, FLOAT, BOOLEAN, INT)

    @classmethod
    def is_attribute(cls, element: etree._Element) -> bool:
        """element is an attribute if it ends with one of the dtypes."""
        return element.tag.endswith(cls._DTYPES)

    @classmethod
    def is_valid(cls, element: etree._Element) -> bool:
        return element.tag.endswith(
            tuple(v for v in vars(cls).values() if not v.startswith("_"))
        )

    @classmethod
    def get_dtypes(cls) -> tuple:
        return cls._DTYPES


tag = TagXES


#: Mapping from column name to the set of XES types it was declared with.
Dtypes = dict[str, set[str]]


def _record_dtype(dtypes: Optional[Dtypes], key: str, xes_type: str) -> None:
    if dtypes is not None:
        dtypes.setdefault(key, set()).add(xes_type)


def extract_case_attributes(
    trace: etree._Element, ns: dict, dtypes: Optional[Dtypes] = None
) -> Event:
    """
    Extracts case-level attributes from the trace.

    Using findall for case attributes is faster than using iter since
    cases has fewer attributes than events.

    Args:
        trace (etree._Element): The trace element.
        ns (dict): Namespace mapping for XML parsing.
        dtypes (Dtypes, optional): If given, updated in place with the XES
            type each attribute is declared with.

    Returns:
        Event: A dictionary of case-level attributes.
    """
    case_attrs = Event()
    for attr in tag.get_dtypes():
        # Find all attributes of the given type in the trace
        for e in trace.findall(attr, ns):
            key = f'case:{e.get("key")}'
            case_attrs[key] = e.get("value")
            _record_dtype(dtypes, key, attr)
    return case_attrs


def extract_event_attributes(
    event: etree._Element, dtypes: Optional[Dtypes] = None
) -> Event:
    """
    Extracts attributes from an event element.

    Using iter is slightly faster than findall for events since
    there many events and event attributes in a trace.

    Args:
        event (etree._Element): The event element.
        dtypes (Dtypes, optional): If given, updated in place with the XES
            type each attribute is declared with.

    Returns:
        Event: A dictionary of event attributes.
    """
    event_attrs = Event()
    for e_attr in event.iter():
        if tag.is_attribute(e_attr):
            key = e_attr.get("key")
            event_attrs[key] = e_attr.get("value")
            _record_dtype(dtypes, key, etree.QName(e_attr).localname)
    return event_attrs


def parse_trace(
    trace: etree._Element, ns: dict, dtypes: Optional[Dtypes] = None
) -> list[Event]:
    """Parses a list of XML elements representing a trace.

    Args:
        trace (list[etree._Element]): List of XML elements representing a trace from a XES file.
        dtypes (Dtypes, optional): If given, updated in place with the XES
            type each attribute is declared with.

    Returns:
        list[Event]: The respective events from the trace.
    """

    if isinstance(trace, bytes):
        trace = etree.fromstring(trace)

    case_attrs = extract_case_attributes(trace, ns, dtypes)

    # Parse each event
    parsed_events = []
    events = trace.findall(tag.EVENT, ns)
    for event in events:
        event_attrs = extract_event_attributes(event, dtypes)

        # Add case-level attributes to event attributes
        event_attrs.update(case_attrs)
        parsed_events.append(event_attrs)

        # Clear the event to free memory
        event.clear()

    trace.clear()
    return parsed_events


def _parse_trace_with_dtypes(
    trace: etree._Element, ns: dict
) -> tuple[list[Event], Dtypes]:
    """:func:`parse_trace` for worker processes, which cannot share a dict."""
    dtypes: Dtypes = {}
    return parse_trace(trace, ns, dtypes), dtypes


def _cast_column(values: pd.Series, xes_type: str) -> pd.Series:
    """Cast string ``values`` to ``xes_type``; raises if a value does not fit."""
    if xes_type == tag.FLOAT:
        return pd.to_numeric(values, errors="raise").astype("float64")
    if xes_type == tag.INT:
        return pd.to_numeric(values, errors="raise").astype("Int64")
    if xes_type == tag.BOOLEAN:
        lowered = values.str.lower()
        if not lowered.dropna().isin(["true", "false"]).all():
            raise ValueError("not a XES boolean")
        return lowered.map({"true": True, "false": False}).astype("boolean")
    if xes_type == tag.DATE:
        return pd.to_datetime(values, utc=True, format="ISO8601")
    return values


def apply_xes_dtypes(log: pd.DataFrame, dtypes: Dtypes) -> pd.DataFrame:
    """Cast each column to the XES type its attribute is declared with.

    A column declared with more than one type (e.g. ``<int>`` on one event,
    ``<string>`` on another), or holding a value that does not parse as its
    declared type, is left as strings.
    """
    for column, xes_types in dtypes.items():
        if len(xes_types) != 1 or column not in log.columns:
            continue
        try:
            log[column] = _cast_column(log[column], next(iter(xes_types)))
        except (ValueError, TypeError, AttributeError):
            pass
    return log


def lazy_serialize(
    elements: list[etree._Element],
) -> Generator[bytes, None, None]:
    """Lazy serialization of a list of XML elements. Used for parallel processing."""
    for element in elements:
        yield etree.tostring(element)


def read_xes(filepath: str, n_jobs: int = None) -> pd.DataFrame:
    """Reads an event log from a XES file.

    Rough overview:
        This function reads an event log from a XES file. It uses the lxml library to
        parse the XML file. The function is parallelized using the joblib library.

        1. For each trace, the function `_parse_trace` is called.
        2. Extract the case attributes and all the events from the trace.
        3. For each event, extract the event attributes.
        4. Update the event attributes with the case attributes.
        5. Append the event to the final list of events corresponding to the trace.
        6. Return trace and repeat.

    Args:
        filepath (str): Filepath to the XES file.
        n_jobs (int, optional): Number of CPU cores to use. If None, only one core
        is used. Defaults to None.

    Attribute values are cast to the type the XES file declares for them
    (``float`` -> float64, ``int`` -> Int64, ``boolean`` -> boolean,
    ``date`` -> UTC datetime, ``string`` -> str). A key declared with more
    than one type is kept as strings.

    Returns:
        pd.DataFrame: the event log, one row per event.
    """
    tree = etree.parse(filepath).getroot()
    ns = tree.nsmap

    traces = tree.findall(tag.TRACE, ns)

    dtypes: Dtypes = {}
    if n_jobs in [1, None]:
        log = []
        for trace in traces:
            log.extend(parse_trace(trace, ns, dtypes))
    else:
        from functools import partial

        parse_trace_partial = partial(_parse_trace_with_dtypes, ns=ns)

        traces = lazy_serialize(traces)
        results = Parallel(n_jobs=n_jobs)(
            delayed(parse_trace_partial)(trace) for trace in traces
        )
        log = list(chain.from_iterable(events for events, _ in results))
        for _, trace_dtypes in results:
            for key, xes_types in trace_dtypes.items():
                dtypes.setdefault(key, set()).update(xes_types)

    log = pd.DataFrame(log)

    return apply_xes_dtypes(log, dtypes)
