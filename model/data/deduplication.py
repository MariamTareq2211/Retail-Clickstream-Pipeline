"""Interaction deduplication and repeat-signal extraction (Plan.md 1.1).

The raw log contains 3.19M exact duplicate rows produced by session refreshes
and rapid re-clicking. Dropping them outright would discard genuine repeat
interest, while keeping them as separate rows would let one spammy session
outweigh a purchase. The blueprint's answer is aggregation with an explicit
``interaction_count`` column, implemented here with one deliberate refinement.

Two grains are supported
------------------------
``timestamped`` (default)
    Collapse rows that are identical in ``(user, product, event, timestamp)``.
    This removes true click-spam while preserving one row per real moment in
    time, which is what the time-decayed model in Module 2 needs. Aggregating
    across all time (the naive reading of 1.1) would destroy that signal.

``collapsed``
    Aggregate the entire user-item-event history into a single row and keep
    ``first_event_ts`` / ``last_event_ts``. This reproduces 1.1 literally but
    makes exponential decay coarser; it is kept for ablation purposes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from model.config.config_schema import Module1Config
from model.core.logger import get_logger

_LOGGER = get_logger(__name__)

_KEY_COLUMNS = ("user_key", "product_id", "event_type_key")


@dataclass(frozen=True)
class DeduplicationStats:
    """Rows in/out and the shape of the repeat-count signal."""

    grain: str
    rows_in: int
    rows_out: int
    rows_removed: int
    duplicate_ratio: float
    mean_interaction_count: float
    max_interaction_count: int
    p99_interaction_count: float

    def to_dict(self) -> dict[str, float | int | str]:
        """Serialisable representation for the stage manifest."""
        return {
            "grain": self.grain,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_removed": self.rows_removed,
            "duplicate_ratio": round(self.duplicate_ratio, 6),
            "mean_interaction_count": round(self.mean_interaction_count, 4),
            "max_interaction_count": self.max_interaction_count,
            "p99_interaction_count": round(self.p99_interaction_count, 4),
        }


def deduplicate_events(
    events: pd.DataFrame,
    config: Module1Config,
) -> tuple[pd.DataFrame, DeduplicationStats]:
    """Aggregate duplicate interactions into one row per deduplication grain.

    Args:
        events: Raw, timestamp-sorted interaction frame.
        config: Validated Module 1 configuration (``dedup.grain`` selects the
            aggregation level).

    Returns:
        Tuple of the deduplicated frame (one row per grain key, with an
        ``interaction_count`` column) and the summary statistics.

    Raises:
        ValueError: If the input is empty or the configured grain is unknown.
    """
    if events.empty:
        raise ValueError("Cannot deduplicate an empty interaction frame.")

    timestamp = config.data.timestamp_column
    grain = config.dedup.grain

    if grain == "timestamped":
        keys = [*_KEY_COLUMNS, timestamp]
    elif grain == "collapsed":
        keys = list(_KEY_COLUMNS)
    else:  # pragma: no cover - guarded by config validation
        raise ValueError(f"Unsupported deduplication grain {grain!r}.")

    rows_in = len(events)

    # Counting rows per grain key yields the repeat signal without materialising
    # an extra copy of the 8M-row frame.
    deduplicated = (
        events.groupby(keys, observed=True, sort=False)
        .size()
        .rename("interaction_count")
        .reset_index()
    )

    if grain == "collapsed":
        # Preserve the temporal envelope so Module 2 can still apply decay
        # approximately (last interaction is the most informative anchor).
        envelope = events.groupby(keys, observed=True, sort=False).agg(
            first_event_ts=(timestamp, "min"),
            last_event_ts=(timestamp, "max"),
        )
        deduplicated = deduplicated.merge(
            envelope.reset_index(), on=keys, how="left", validate="one_to_one"
        )

    deduplicated["interaction_count"] = deduplicated["interaction_count"].astype("int32")

    # Deterministic ordering: the pipeline and every cached artifact depend on it.
    sort_column = "last_event_ts" if grain == "collapsed" else timestamp
    deduplicated = deduplicated.sort_values(
        [sort_column, "user_key", "product_id", "event_type_key"], kind="mergesort"
    ).reset_index(drop=True)

    duplicate_keys = int(deduplicated.duplicated(subset=keys).sum())
    if duplicate_keys:  # pragma: no cover - would indicate a logic bug
        raise AssertionError(f"{duplicate_keys} duplicated grain keys after aggregation.")

    counts = deduplicated["interaction_count"].to_numpy()
    rows_out = len(deduplicated)
    stats = DeduplicationStats(
        grain=grain,
        rows_in=rows_in,
        rows_out=rows_out,
        rows_removed=rows_in - rows_out,
        duplicate_ratio=(rows_in - rows_out) / rows_in if rows_in else 0.0,
        mean_interaction_count=float(np.mean(counts)),
        max_interaction_count=int(np.max(counts)),
        p99_interaction_count=float(np.percentile(counts, 99)),
    )

    _LOGGER.info(
        "Deduplication (%s grain): %s -> %s rows (%.2f%% collapsed) | "
        "interaction_count mean=%.2f, p99=%.1f, max=%s",
        grain,
        f"{stats.rows_in:,}",
        f"{stats.rows_out:,}",
        stats.duplicate_ratio * 100,
        stats.mean_interaction_count,
        stats.p99_interaction_count,
        f"{stats.max_interaction_count:,}",
    )
    return deduplicated, stats
