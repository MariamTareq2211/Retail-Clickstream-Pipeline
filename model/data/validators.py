"""Data-contract validation executed before any transformation.

Each check records one of three statuses:

``pass``  The contract holds.
``warn``  The data is usable but degraded; the pipeline continues and the message
          is persisted in the manifest for the thesis appendix.
``fail``  Continuing would produce silently wrong features, so the pipeline stops.

Checks never modify the data; they only observe and report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from model.config.config_schema import Module1Config

PASS = "pass"
WARN = "warn"
FAIL = "fail"


@dataclass
class Check:
    """One validation observation."""

    name: str
    status: str
    detail: str


@dataclass
class ValidationReport:
    """Ordered collection of checks for a single dataset."""

    stage: str
    checks: list[Check] = field(default_factory=list)

    def add(self, name: str, status: str, detail: str) -> None:
        """Append a check result."""
        self.checks.append(Check(name=name, status=status, detail=detail))

    @property
    def failures(self) -> list[Check]:
        """Checks that block the pipeline."""
        return [check for check in self.checks if check.status == FAIL]

    @property
    def warnings(self) -> list[Check]:
        """Checks that are reported but tolerated."""
        return [check for check in self.checks if check.status == WARN]

    @property
    def ok(self) -> bool:
        """True when no check failed."""
        return not self.failures

    def to_dict(self) -> dict[str, Any]:
        """Serialisable representation for the manifest."""
        return {
            "stage": self.stage,
            "ok": self.ok,
            "checks": [
                {"name": check.name, "status": check.status, "detail": check.detail}
                for check in self.checks
            ],
        }


class DataValidationError(RuntimeError):
    """Raised when a hard data-contract check fails."""

    def __init__(self, report: ValidationReport) -> None:
        details = "\n".join(f"  - {check.name}: {check.detail}" for check in report.failures)
        super().__init__(f"{report.stage} validation failed:\n{details}")
        self.report = report


def assert_no_failures(report: ValidationReport) -> None:
    """Raise ``DataValidationError`` if any hard check failed."""
    if not report.ok:
        raise DataValidationError(report)


def validate_products(products: pd.DataFrame, config: Module1Config) -> ValidationReport:
    """Validate the product catalogue against the feature-engineering contract.

    Args:
        products: Product frame returned by the loader.
        config: Validated Module 1 configuration.

    Returns:
        A populated ``ValidationReport`` (failing checks do not raise here).
    """
    report = ValidationReport(stage="products")
    price_column = config.price.column

    report.add(
        "row_count",
        PASS if len(products) else FAIL,
        f"{len(products):,} product rows.",
    )
    if not len(products):
        return report

    duplicate_ids = int(products["product_id"].duplicated().sum())
    report.add(
        "unique_product_id",
        PASS if duplicate_ids == 0 else FAIL,
        f"{duplicate_ids:,} duplicated product identifiers.",
    )

    placeholder_rows = int((products["product_id"] == -1).sum())
    report.add(
        "placeholder_removed",
        PASS if placeholder_rows == 0 else FAIL,
        f"{placeholder_rows:,} rows with product_id = -1 (placeholder must be removed upstream).",
    )

    null_ids = int(products["product_id"].isna().sum())
    report.add("null_product_id", PASS if null_ids == 0 else FAIL, f"{null_ids:,} null ids.")

    negative_prices = int((products[price_column] < 0).sum())
    report.add(
        "negative_price",
        PASS if negative_prices == 0 else FAIL,
        f"{negative_prices:,} negative prices.",
    )

    null_prices = int(products[price_column].isna().sum())
    report.add(
        "null_price",
        PASS if null_prices == 0 else WARN,
        f"{null_prices:,} null prices (imputed from the train median).",
    )

    # Text fields: null is a contract violation, 'Unknown' is a legitimate
    # sentinel and only reported so the unknown share stays visible over time.
    for column in config.text.field_prefixes:
        if column not in products.columns:
            report.add(f"text_column_{column}", FAIL, "Column missing from the catalogue.")
            continue
        nulls = int(products[column].isna().sum())
        report.add(
            f"text_null_{column}",
            PASS if nulls == 0 else FAIL,
            f"{nulls:,} null values.",
        )
        unknown_share = float(
            (products[column].astype(str) == config.text.unknown_value).mean() * 100
        )
        report.add(
            f"text_unknown_share_{column}",
            PASS,
            f"{unknown_share:.2f}% encoded as {config.text.unknown_value!r}.",
        )

    price_series = products[price_column].dropna()
    if len(price_series):
        report.add(
            "price_distribution",
            PASS,
            (
                f"min={price_series.min():,.2f}, median={price_series.median():,.2f}, "
                f"max={price_series.max():,.2f}, skew={price_series.skew():.2f}."
            ),
        )

    return report


def validate_events(
    events: pd.DataFrame,
    products: pd.DataFrame,
    config: Module1Config,
) -> ValidationReport:
    """Validate the interaction log before deduplication.

    Args:
        events: Interaction frame returned by the loader.
        products: Product frame, used for referential-integrity checks.
        config: Validated Module 1 configuration.

    Returns:
        A populated ``ValidationReport``.
    """
    report = ValidationReport(stage="events")
    timestamp = config.data.timestamp_column

    report.add(
        "row_count",
        PASS if len(events) else FAIL,
        f"{len(events):,} raw interaction rows.",
    )
    if not len(events):
        return report

    for column in (*config.data.required_event_columns, timestamp):
        nulls = int(events[column].isna().sum())
        report.add(
            f"null_{column}",
            PASS if nulls == 0 else FAIL,
            f"{nulls:,} null values.",
        )

    duplicates = int(events.duplicated().sum())
    report.add(
        "exact_duplicate_rows",
        PASS,
        f"{duplicates:,} exact duplicates ({duplicates / len(events) * 100:.2f}%), "
        "collapsed by the deduplication stage.",
    )

    catalog_ids = set(products["product_id"].unique())
    orphan_mask = ~events["product_id"].isin(catalog_ids)
    orphans = int(orphan_mask.sum())
    if orphans:
        sample = events.loc[orphan_mask, "product_id"].head(5).tolist()
        report.add(
            "referential_integrity",
            FAIL,
            f"{orphans:,} events reference products outside the catalogue (sample: {sample}).",
        )
    else:
        report.add(
            "referential_integrity",
            PASS,
            "Every event references a catalogue product.",
        )

    distribution = events["event_type_key"].value_counts(normalize=True).sort_index()
    report.add(
        "event_type_distribution",
        PASS,
        ", ".join(f"{int(k)}: {v * 100:.2f}%" for k, v in distribution.items()),
    )

    report.add(
        "timestamp_range",
        PASS,
        f"{events[timestamp].min()} -> {events[timestamp].max()} (UTC).",
    )

    if events[timestamp].duplicated().all():
        report.add(
            "timestamp_resolution",
            FAIL,
            "All events share a single timestamp; a temporal split is impossible.",
        )

    report.add(
        "unique_users_products",
        PASS,
        (
            f"{events['user_key'].nunique():,} users, "
            f"{events['product_id'].nunique():,} products."
        ),
    )

    return report
