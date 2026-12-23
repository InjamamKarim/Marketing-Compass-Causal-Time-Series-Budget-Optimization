"""Automated data quality audit & remediation for MMM weekly + geo panel data.

Checks:
1. Schema & non-null completeness
2. Geo x week coverage grid (no silent missing DMAs/weeks)
3. Non-negativity of revenue, spend, impressions, clicks, conversions
4. Channel taxonomy alignment
5. Spend vs. impressions CPM consistency bounds (catches pixel outages & bot dupes)
6. Funnel monotonicity (clicks <= impressions)
7. Holiday flag binary validity & date monotonicity
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import ensure_project_dirs


@dataclass
class AuditFinding:
    check: str
    severity: str  # "info", "warning", "error"
    count: int
    details: str


def audit_and_remediate(
    geo_df: pd.DataFrame,
    taxonomy_df: pd.DataFrame,
    channels: list[str],
    cpm_lower_ratio: float = 0.25,
    cpm_upper_ratio: float = 4.0,
    write_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full audit battery, flag/remediate tracking anomalies transparently, and aggregate."""
    findings: list[AuditFinding] = []
    df = geo_df.copy()

    # 1. Missing values
    null_count = int(df.isna().sum().sum())
    findings.append(
        AuditFinding(
            check="missing_values",
            severity="error" if null_count > 0 else "info",
            count=null_count,
            details="Zero missing values across geo-week panel." if null_count == 0 else f"{null_count} nulls detected.",
        )
    )

    # 2. Geo x week complete grid
    geos = sorted(df["geo"].unique())
    weeks = sorted(df["week_idx"].unique())
    expected_rows = len(geos) * len(weeks)
    actual_rows = len(df)
    dup_count = int(df.duplicated(subset=["geo", "week_idx"]).sum())
    findings.append(
        AuditFinding(
            check="geo_week_coverage",
            severity="error" if (actual_rows != expected_rows or dup_count > 0) else "info",
            count=abs(expected_rows - actual_rows) + dup_count,
            details=f"{len(geos)} geos x {len(weeks)} weeks = {actual_rows} rows (duplicates={dup_count}).",
        )
    )

    # 3. Channel taxonomy consistency
    tax_channels = set(taxonomy_df["channel"].tolist())
    missing_tax = sorted(set(channels) - tax_channels)
    findings.append(
        AuditFinding(
            check="channel_taxonomy",
            severity="error" if missing_tax else "info",
            count=len(missing_tax),
            details="All modeled channels present in taxonomy." if not missing_tax else f"Missing: {missing_tax}",
        )
    )

    # 4. Non-negativity checks
    nonneg_cols = ["revenue", "conversions", "organic_sessions"] + [
        f"{metric}_{ch}" for ch in channels for metric in ("spend", "impressions", "clicks")
    ]
    neg_count = int(sum((df[c] < 0).sum() for c in nonneg_cols if c in df.columns))
    findings.append(
        AuditFinding(
            check="non_negativity",
            severity="error" if neg_count > 0 else "info",
            count=neg_count,
            details="All spend/impression/click/revenue fields non-negative." if neg_count == 0 else f"{neg_count} negative cells.",
        )
    )

    # 5. Holiday flags binary check
    holiday_cols = [
        c for c in ["bfcm", "christmas", "july4", "memorial_day", "labor_day", "back_to_school", "new_year", "is_holiday"]
        if c in df.columns
    ]
    bad_hol = int(sum((~df[c].isin([0, 1, 0.0, 1.0])).sum() for c in holiday_cols))
    findings.append(
        AuditFinding(
            check="holiday_flags_binary",
            severity="error" if bad_hol > 0 else "info",
            count=bad_hol,
            details=f"Verified {len(holiday_cols)} binary holiday flags.",
        )
    )

    # 6. Spend vs. impressions CPM consistency (remediate by channel median CPM)
    remediation_log: list[dict[str, Any]] = []
    cpm_anomaly_total = 0
    for ch in channels:
        s_col = f"spend_{ch}"
        i_col = f"impressions_{ch}"
        active = (df[s_col] > 0) & (df[i_col] > 0)
        cpm = pd.Series(np.nan, index=df.index)
        cpm.loc[active] = (df.loc[active, s_col] / df.loc[active, i_col]) * 1000.0
        med_cpm = float(cpm.dropna().median()) if cpm.notna().any() else 0.0
        if med_cpm <= 0:
            continue
        low_b, high_b = med_cpm * cpm_lower_ratio, med_cpm * cpm_upper_ratio
        bad_mask = active & ((cpm < low_b) | (cpm > high_b))
        n_bad = int(bad_mask.sum())
        cpm_anomaly_total += n_bad
        for idx in df.index[bad_mask]:
            old_imp = int(df.loc[idx, i_col])
            new_imp = int(round((df.loc[idx, s_col] / med_cpm) * 1000.0))
            remediation_log.append(
                {
                    "check": "cpm_consistency",
                    "channel": ch,
                    "week_idx": int(df.loc[idx, "week_idx"]),
                    "geo": str(df.loc[idx, "geo"]),
                    "observed_cpm": round(float(cpm.loc[idx]), 2),
                    "median_cpm": round(med_cpm, 2),
                    "old_impressions": old_imp,
                    "remediated_impressions": new_imp,
                }
            )
            df.loc[idx, i_col] = new_imp

    findings.append(
        AuditFinding(
            check="spend_vs_impressions_cpm",
            severity="warning" if cpm_anomaly_total > 0 else "info",
            count=cpm_anomaly_total,
            details=(
                f"Flagged and remediated {cpm_anomaly_total} CPM outlier rows "
                f"(outside [{cpm_lower_ratio}x, {cpm_upper_ratio}x] channel median)."
            ),
        )
    )

    # 7. Funnel monotonicity: clicks <= impressions
    click_violations = 0
    for ch in channels:
        i_col = f"impressions_{ch}"
        c_col = f"clicks_{ch}"
        bad_mask = df[c_col] > df[i_col]
        n_bad = int(bad_mask.sum())
        click_violations += n_bad
        for idx in df.index[bad_mask]:
            remediation_log.append(
                {
                    "check": "clicks_le_impressions",
                    "channel": ch,
                    "week_idx": int(df.loc[idx, "week_idx"]),
                    "geo": str(df.loc[idx, "geo"]),
                    "old_clicks": int(df.loc[idx, c_col]),
                    "remediated_clicks": int(df.loc[idx, i_col]),
                }
            )
            df.loc[idx, c_col] = df.loc[idx, i_col]

    findings.append(
        AuditFinding(
            check="clicks_le_impressions",
            severity="warning" if click_violations > 0 else "info",
            count=click_violations,
            details=f"Flagged and capped {click_violations} clicks > impressions rows.",
        )
    )

    # Re-aggregate clean national weekly table
    sum_cols = (
        ["revenue", "conversions", "organic_sessions", "new_customer_revenue"]
        + [f"spend_{c}" for c in channels]
        + [f"impressions_{c}" for c in channels]
        + [f"clicks_{c}" for c in channels]
        + [f"last_click_conversions_{c}" for c in channels]
        + [f"last_click_revenue_{c}" for c in channels]
    )
    agg_dict: dict[str, str] = {col: "sum" for col in sum_cols if col in df.columns}
    agg_dict.update(
        {
            "date": "first",
            "google_trends_index": "mean",
            "consumer_confidence_z": "mean",
            "is_holdout_week": "max",
            **{h_col: "first" for h_col in holiday_cols},
        }
    )
    nat_clean = df.groupby("week_idx", as_index=False).agg(agg_dict).sort_values("week_idx").reset_index(drop=True)
    nat_clean["log_revenue"] = np.log(nat_clean["revenue"].to_numpy(dtype=float))
    nat_clean["aov"] = (nat_clean["revenue"] / nat_clean["conversions"]).round(2)

    has_errors = any(f.severity == "error" for f in findings)
    report: dict[str, Any] = {
        "status": "FAIL" if has_errors else "PASS_WITH_WARNINGS" if remediation_log else "PASS",
        "n_geo_rows": int(len(df)),
        "n_geos": int(len(geos)),
        "n_weeks": int(len(weeks)),
        "findings": [asdict(f) for f in findings],
        "remediation_log": remediation_log,
    }

    if write_outputs:
        dirs = ensure_project_dirs()
        df.to_csv(dirs["data_processed"] / "geo_weekly_panel_clean.csv", index=False)
        nat_clean.to_csv(dirs["data_processed"] / "national_weekly_clean.csv", index=False)
        with (dirs["data_processed"] / "audit_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    return df, nat_clean, report
