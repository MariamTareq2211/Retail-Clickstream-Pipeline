"""Chronological train / validation / test splitting (Plan.md 1.2).

The split is the backbone of the leakage story: every feature that is fitted
later (TF-IDF vocabulary, price imputation, price scaler, user profiles) is fitted
on the *training* slice only. A random split would place future interactions in
the training set and make offline metrics optimistic, so the pipeline refuses to
run without a real timestamp.

Cutoffs are global (one boundary for the whole population) rather than per-user,
because that is what production looks like: at deployment time the model only
knows the past, for everyone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from model.config.config_schema import Module1Config
from model.core.logger import get_logger

_LOGGER = get_logger(__name__)

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class TemporalCutoffs:
    """Upper (exclusive) time boundaries for the train and validation slices."""

    mode: str
    train_end: pd.Timestamp
    val_end: pd.Timestamp

    def to_dict(self) -> dict[str, str]:
        """Serialisable representation for the split manifest."""
        return {
            "mode": self.mode,
            "train_end": self.train_end.isoformat(),
            "val_end": self.val_end.isoformat(),
        }


@dataclass
class SplitResult:
    """Container for the split frames, the cutoffs and the audit report."""

    splits: dict[str, pd.DataFrame]
    cutoffs: TemporalCutoffs
    report: dict[str, Any]


def _to_utc(value: str) -> pd.Timestamp:
    """Parse an ISO string and normalise it to a UTC timestamp."""
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _utc_ns(series: pd.Series) -> np.ndarray:
    """Convert a timezone-aware timestamp series to int64 nanoseconds (UTC).

    Keeping the arithmetic in integers avoids the ambiguity of comparing
    timezone-aware pandas objects across DST-less UTC data and is faster on 5M
    rows than repeated ``pd.Timestamp`` comparisons.
    """
    return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]").astype("int64")


def compute_cutoffs(events: pd.DataFrame, config: Module1Config) -> TemporalCutoffs:
    """Derive the two chronological boundaries from the configuration.

    Args:
        events: Deduplicated interaction frame.
        config: Validated Module 1 configuration.

    Returns:
        The ``TemporalCutoffs`` used to label every row.

    Raises:
        ValueError: If the split configuration does not produce two ascending
            boundaries (for example, an empty interaction frame).
    """
    if events.empty:
        raise ValueError("Cannot compute temporal cutoffs on an empty frame.")

    split_config = config.split
    timestamp = config.data.timestamp_column

    if split_config.mode == "fixed_date":
        assert split_config.fixed_cutoffs is not None  # guaranteed by validation
        train_end = _to_utc(split_config.fixed_cutoffs[0])
        val_end = _to_utc(split_config.fixed_cutoffs[1])
    else:
        values = _utc_ns(events[timestamp])
        train_boundary, val_boundary = np.quantile(
            values,
            [split_config.train_ratio, split_config.train_ratio + split_config.val_ratio],
        )
        train_end = pd.Timestamp(int(train_boundary), unit="ns", tz="UTC")
        val_end = pd.Timestamp(int(val_boundary), unit="ns", tz="UTC")

    if train_end > val_end:
        raise ValueError(
            f"Computed cutoffs are not ascending: train_end={train_end}, val_end={val_end}."
        )

    _LOGGER.info(
        "Temporal cutoffs (%s): train < %s <= val < %s <= test",
        split_config.mode,
        train_end,
        val_end,
    )
    return TemporalCutoffs(mode=split_config.mode, train_end=train_end, val_end=val_end)


def assign_split_labels(events: pd.DataFrame, cutoffs: TemporalCutoffs, config: Module1Config) -> pd.Series:
    """Label every interaction as ``train``, ``val`` or ``test``.

    Assignment uses half-open intervals (``ts < cutoff``), so an event exactly on
    a boundary belongs to the later split and no row can appear twice.

    Args:
        events: Deduplicated interaction frame.
        cutoffs: Boundaries produced by :func:`compute_cutoffs`.
        config: Validated Module 1 configuration.

    Returns:
        A pandas ``Categorical`` series aligned with ``events.index``.
    """
    values = _utc_ns(events[config.data.timestamp_column])
    train_boundary = np.int64(cutoffs.train_end.value)
    val_boundary = np.int64(cutoffs.val_end.value)

    labels = np.where(
        values < train_boundary,
        "train",
        np.where(values < val_boundary, "val", "test"),
    )
    return pd.Categorical(labels, categories=list(SPLITS), ordered=True)


def _iso(value: pd.Timestamp | None) -> str | None:
    """Format a timestamp for JSON, tolerating empty splits."""
    return None if value is None else value.isoformat()


def _split_summary(frame: pd.DataFrame, timestamp: str, total_events: int) -> dict[str, Any]:
    """Describe one split: volume, population, time range and event mix."""
    if frame.empty:
        return {
            "events": 0,
            "share_of_events_pct": 0.0,
            "users": 0,
            "items": 0,
            "start": None,
            "end": None,
            "event_type_share_pct": {},
        }

    distribution = frame["event_type_key"].value_counts(normalize=True).sort_index()
    return {
        "events": int(len(frame)),
        "share_of_events_pct": round(len(frame) / total_events * 100, 4),
        "users": int(frame["user_key"].nunique()),
        "items": int(frame["product_id"].nunique()),
        "start": _iso(frame[timestamp].min()),
        "end": _iso(frame[timestamp].max()),
        "event_type_share_pct": {
            int(event_type): round(float(share) * 100, 4)
            for event_type, share in distribution.items()
        },
    }


def _cold_start_summary(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    timestamp: str,
) -> dict[str, Any]:
    """Quantify how much of a split involves users or items unseen in training.

    Cold-start is reported, never silently dropped: an item that never appeared
    in training cannot be recommended from learned user profiles, so its presence
    in the evaluation split directly caps the achievable metric.
    """
    if frame.empty:
        return {
            "users_unseen_in_train": 0,
            "users_unseen_in_train_pct": 0.0,
            "items_unseen_in_train": 0,
            "items_unseen_in_train_pct": 0.0,
            "events_on_unseen_items_pct": 0.0,
            "events_on_unseen_users_pct": 0.0,
        }

    train_users = set(train["user_key"].unique())
    train_items = set(train["product_id"].unique())

    split_users = set(frame["user_key"].unique())
    split_items = set(frame["product_id"].unique())

    unseen_users = split_users - train_users
    unseen_items = split_items - train_items

    events_on_unseen_items = float((~frame["product_id"].isin(train_items)).mean() * 100)
    events_on_unseen_users = float((~frame["user_key"].isin(train_users)).mean() * 100)

    return {
        "users_unseen_in_train": len(unseen_users),
        "users_unseen_in_train_pct": round(len(unseen_users) / max(len(split_users), 1) * 100, 4),
        "items_unseen_in_train": len(unseen_items),
        "items_unseen_in_train_pct": round(len(unseen_items) / max(len(split_items), 1) * 100, 4),
        "events_on_unseen_items_pct": round(events_on_unseen_items, 4),
        "events_on_unseen_users_pct": round(events_on_unseen_users, 4),
    }


def split_events(events: pd.DataFrame, config: Module1Config) -> SplitResult:
    """Split the interaction log chronologically and audit the result.

    Args:
        events: Deduplicated interaction frame.
        config: Validated Module 1 configuration.

    Returns:
        A ``SplitResult`` with one DataFrame per split (each carrying a ``split``
        column), the cutoffs, and a JSON-ready report.

    Raises:
        AssertionError: If the produced slices overlap in time, which would
            indicate a boundary or labelling bug.
    """
    timestamp = config.data.timestamp_column
    cutoffs = compute_cutoffs(events, config)
    labels = assign_split_labels(events, cutoffs, config)

    labelled = events.copy()
    labelled["split"] = labels

    splits = {
        name: labelled.loc[labelled["split"] == name].reset_index(drop=True)
        for name in SPLITS
    }

    # Integrity gate: a single overlapping row would invalidate every metric
    # computed downstream, so this is an assertion and not a warning.
    for earlier, later in (("train", "val"), ("val", "test"), ("train", "test")):
        if splits[earlier].empty or splits[later].empty:
            continue
        assert splits[earlier][timestamp].max() < splits[later][timestamp].min(), (
            f"{earlier} and {later} overlap in time; check the split boundaries."
        )

    for name in ("val", "test"):
        if splits[name].empty:
            _LOGGER.warning("Split %r is empty - the configured ratios are too narrow.", name)

    total_events = len(labelled)
    report: dict[str, Any] = {
        "mode": cutoffs.mode,
        "ratios": {
            "train": config.split.train_ratio,
            "val": config.split.val_ratio,
            "test": config.split.test_ratio,
        },
        "cutoffs": cutoffs.to_dict(),
        "splits": {
            name: _split_summary(splits[name], timestamp, total_events) for name in SPLITS
        },
        "cold_start_vs_train": {
            name: _cold_start_summary(splits[name], splits["train"], timestamp)
            for name in ("val", "test")
        },
        "integrity": {
            "temporally_disjoint": True,
            "train_end_observed": _iso(splits["train"][timestamp].max() if not splits["train"].empty else None),
            "val_start_observed": _iso(splits["val"][timestamp].min() if not splits["val"].empty else None),
        },
    }

    _LOGGER.info(
        "Split sizes: train=%s | val=%s | test=%s",
        f"{len(splits['train']):,}",
        f"{len(splits['val']):,}",
        f"{len(splits['test']):,}",
    )

    return SplitResult(splits=splits, cutoffs=cutoffs, report=report)
