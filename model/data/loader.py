"""Loading layer for the two raw datasets.

Responsibilities
----------------
* Verify the input files exist and expose the columns the pipeline needs.
* Read only the required columns (the interaction file is large; reading unused
  columns multiplies memory without adding information).
* Enforce the intended dtypes and normalise the event timestamp to UTC.

The loader never mutates or filters data. Validation, deduplication and splitting
are separate stages so each one can be tested and re-run independently.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from model.config.config_schema import Module1Config
from model.core.logger import get_logger
from model.core.paths import resolve_path

_LOGGER = get_logger(__name__)


class DataContractError(RuntimeError):
    """Raised when an input file is missing or does not match the data contract."""


def _read_parquet_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read selected columns after verifying they exist in the parquet schema.

    Moving the existence check to the schema avoids pyarrow's generic
    ``ArrowInvalid`` message and lets the loader explain how to fix the problem.

    Args:
        path: Parquet file to read.
        columns: Exact column names required by the pipeline.

    Returns:
        A DataFrame containing exactly ``columns``.

    Raises:
        DataContractError: If the file is missing or a column is absent.
    """
    if not path.exists():
        raise DataContractError(
            f"Input file not found: {path}\n"
            "Run diagnosis/fabric_to_my_machine.py to regenerate the parquet files."
        )

    available = set(pq.read_schema(path).names)
    missing = [column for column in columns if column not in available]
    if missing:
        raise DataContractError(
            f"{path.name} is missing required column(s): {missing}.\n"
            f"Available columns: {sorted(available)}.\n"
            "If 'event_ts' is the missing column, re-run the extraction script "
            "(diagnosis/fabric_to_my_machine.py) so the temporal split is possible."
        )

    return pd.read_parquet(path, columns=columns)


def load_products(config: Module1Config) -> pd.DataFrame:
    """Load the product catalogue and enforce its dtypes.

    Args:
        config: Validated Module 1 configuration.

    Returns:
        Product frame with an ``int64`` identifier, ``string`` metadata columns
        and a ``float64`` price.

    Raises:
        DataContractError: If the file or a required column is missing.
    """
    path = resolve_path(config.paths.products)
    products = _read_parquet_columns(path, list(config.data.required_product_columns))

    products["product_id"] = products["product_id"].astype("int64")
    products[config.price.column] = products[config.price.column].astype("float64")

    metadata_columns = [
        column
        for column in config.text.field_prefixes
        if column in products.columns
    ]
    for column in metadata_columns:
        # ``string`` (nullable) keeps non-ASCII brand names intact and makes a
        # null immediately visible instead of silently becoming the literal
        # string "nan" during tokenisation.
        products[column] = products[column].astype("string")

    _LOGGER.info(
        "Loaded products: %s rows x %s columns from %s",
        f"{len(products):,}",
        products.shape[1],
        path.name,
    )
    return products


def load_events(config: Module1Config) -> pd.DataFrame:
    """Load the raw interaction log with a UTC-normalised event timestamp.

    Args:
        config: Validated Module 1 configuration.

    Returns:
        Interaction frame sorted by event time, with ``int64`` keys and a
        timezone-aware ``datetime64[ns, UTC]`` timestamp.

    Raises:
        DataContractError: If the file or a required column is missing, or if the
            timestamp cannot be parsed.
    """
    path = resolve_path(config.paths.events)
    timestamp = config.data.timestamp_column
    columns = [*config.data.required_event_columns, timestamp]

    events = _read_parquet_columns(path, columns)

    for column in ("user_key", "product_id", "event_type_key"):
        events[column] = events[column].astype("int64")

    try:
        events[timestamp] = pd.to_datetime(events[timestamp], utc=True, errors="raise")
    except (TypeError, ValueError) as error:
        raise DataContractError(
            f"Column {timestamp!r} in {path.name} cannot be parsed as a timestamp: {error}"
        ) from error

    # Sorting once here gives every downstream stage a deterministic row order,
    # which keeps deduplication statistics and sampled outputs reproducible.
    events = events.sort_values(
        [timestamp, "user_key", "product_id", "event_type_key"], kind="mergesort"
    ).reset_index(drop=True)

    _LOGGER.info(
        "Loaded events: %s rows from %s | time range %s -> %s",
        f"{len(events):,}",
        path.name,
        events[timestamp].min(),
        events[timestamp].max(),
    )
    return events


def load_inputs(config: Module1Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both datasets in the order the pipeline consumes them."""
    return load_products(config), load_events(config)
