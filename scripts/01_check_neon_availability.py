"""Check current NEON product availability for the project sites.

This script DOES NOT download large data files. It queries the NEON Data API
Products endpoint and records technical availability by site and month.

Project sites:
    SCBI, HARV, BART, MLBS

Core product families:
    - AOP hyperspectral reflectance (DP3.30006.002 and .001)
    - AOP RGB imagery (DP3.30010.001)
    - AOP canopy height model (DP3.30015.001)
    - Plant presence and percent cover (DP1.10058.001)
    - Vegetation structure (DP1.10098.001)
    - Eddy covariance bundle (DP4.00200.001)
    - Flux footprint characteristics are contained in the eddy covariance bundle
      and are therefore represented here through the bundle availability.

Outputs:
    results/tables/neon_product_availability.csv
    results/tables/neon_site_year_availability.csv
    results/tables/neon_common_aop_years.csv

Important:
    NEON's availability visualization describes technical availability: whether
    a site-month record exists. It does not establish that the observations are
    non-null, valid, or scientifically compatible for a particular analysis.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://data.neonscience.org/api/v0"
SITES = ["SCBI", "HARV", "BART", "MLBS"]
START_YEAR = 2013
END_YEAR = 2026
TIMEOUT_SECONDS = 60

# Product roles used in our research framework.
PRODUCTS: dict[str, dict[str, str]] = {
    "aop_hyperspectral_bidirectional": {
        "product_id": "DP3.30006.002",
        "role": "spectral_state",
    },
    "aop_hyperspectral_directional": {
        "product_id": "DP3.30006.001",
        "role": "spectral_state_legacy",
    },
    "aop_rgb": {
        "product_id": "DP3.30010.001",
        "role": "computer_vision_input",
    },
    "aop_chm": {
        "product_id": "DP3.30015.001",
        "role": "structural_state",
    },
    "plant_diversity": {
        "product_id": "DP1.10058.001",
        "role": "biodiversity",
    },
    "vegetation_structure": {
        "product_id": "DP1.10098.001",
        "role": "field_structure",
    },
    "eddy_covariance_bundle": {
        "product_id": "DP4.00200.001",
        "role": "ecosystem_function_and_flux_footprint",
    },
}


def get_headers() -> dict[str, str]:
    """Return request headers, including the token when available."""
    headers = {"Accept": "application/json"}
    token = os.environ.get("NEON_TOKEN")
    if token:
        headers["X-API-Token"] = token
    return headers


def fetch_product(product_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch one NEON product record."""
    url = f"{BASE_URL}/products/{product_id}"

    try:
        response = requests.get(
            url,
            headers=get_headers(),
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        return None, f"request_error: {exc}"

    try:
        payload = response.json()
    except ValueError as exc:
        return None, f"json_error: {exc}"

    data = payload.get("data")
    if not isinstance(data, dict):
        return None, "invalid_response: 'data' is not an object"

    return data, None


def parse_site_months(
    product_name: str,
    product_id: str,
    role: str,
    site: str,
    product_record: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Extract available months for one product and one requested site."""
    # Defensive handling: an API response may contain siteCodes=None or omit it.
    site_records = (product_record or {}).get("siteCodes") or []
    if not isinstance(site_records, list):
        site_records = []

    matching_record: dict[str, Any] | None = None
    for site_record in site_records:
        if not isinstance(site_record, dict):
            continue
        if site_record.get("siteCode") == site:
            matching_record = site_record
            break

    if matching_record is None:
        return [
            {
                "site": site,
                "product_name": product_name,
                "product_id": product_id,
                "role": role,
                "year_month": pd.NA,
                "year": pd.NA,
                "release_type": pd.NA,
                "status": "no_site_record",
            }
        ]

    available_months = matching_record.get("availableMonths") or []
    if not isinstance(available_months, list):
        available_months = []

    # Map each month to its release classification when available.
    release_by_month: dict[str, str] = {}
    available_releases = matching_record.get("availableReleases") or []
    if isinstance(available_releases, list):
        for release_record in available_releases:
            if not isinstance(release_record, dict):
                continue
            release_name = str(release_record.get("release", "UNKNOWN"))
            release_months = release_record.get("availableMonths") or []
            if isinstance(release_months, list):
                for month in release_months:
                    release_by_month[str(month)] = release_name

    rows: list[dict[str, Any]] = []
    for month in available_months:
        month_str = str(month)
        try:
            year = int(month_str[:4])
        except (TypeError, ValueError):
            continue

        if not START_YEAR <= year <= END_YEAR:
            continue

        rows.append(
            {
                "site": site,
                "product_name": product_name,
                "product_id": product_id,
                "role": role,
                "year_month": month_str,
                "year": year,
                "release_type": release_by_month.get(month_str, "UNKNOWN"),
                "status": "available",
            }
        )

    if not rows:
        rows.append(
            {
                "site": site,
                "product_name": product_name,
                "product_id": product_id,
                "role": role,
                "year_month": pd.NA,
                "year": pd.NA,
                "release_type": pd.NA,
                "status": "no_available_months_in_range",
            }
        )

    return rows


def build_availability_table() -> pd.DataFrame:
    """Build the monthly technical-availability inventory."""
    rows: list[dict[str, Any]] = []

    for product_name, meta in PRODUCTS.items():
        product_id = meta["product_id"]
        role = meta["role"]
        print(f"Checking {product_name} ({product_id}) ...")

        product_record, error = fetch_product(product_id)
        if error:
            print(f"  WARNING: {error}")
            for site in SITES:
                rows.append(
                    {
                        "site": site,
                        "product_name": product_name,
                        "product_id": product_id,
                        "role": role,
                        "year_month": pd.NA,
                        "year": pd.NA,
                        "release_type": pd.NA,
                        "status": error,
                    }
                )
            continue

        for site in SITES:
            rows.extend(
                parse_site_months(
                    product_name=product_name,
                    product_id=product_id,
                    role=role,
                    site=site,
                    product_record=product_record,
                )
            )

    columns = [
        "site",
        "product_name",
        "product_id",
        "role",
        "year_month",
        "year",
        "release_type",
        "status",
    ]
    return pd.DataFrame(rows, columns=columns)


def build_site_year_table(monthly: pd.DataFrame) -> pd.DataFrame:
    """Create a site-year matrix of product-family availability."""
    available = monthly[monthly["status"] == "available"].copy()
    if available.empty:
        return pd.DataFrame(columns=["site", "year"])

    available["year"] = available["year"].astype(int)

    # Treat the two hyperspectral revisions as one analysis-level family.
    available["analysis_product"] = available["product_name"]
    available.loc[
        available["product_name"].isin(
            [
                "aop_hyperspectral_bidirectional",
                "aop_hyperspectral_directional",
            ]
        ),
        "analysis_product",
    ] = "aop_hyperspectral"

    year_product = (
        available[["site", "year", "analysis_product"]]
        .drop_duplicates()
        .assign(available=True)
    )

    wide = (
        year_product.pivot_table(
            index=["site", "year"],
            columns="analysis_product",
            values="available",
            aggfunc="max",
            fill_value=False,
        )
        .reset_index()
    )

    expected = [
        "aop_hyperspectral",
        "aop_rgb",
        "aop_chm",
        "plant_diversity",
        "vegetation_structure",
        "eddy_covariance_bundle",
    ]

    for col in expected:
        if col not in wide.columns:
            wide[col] = False

    wide["all_core_products"] = wide[expected].all(axis=1)

    ordered = ["site", "year"] + expected + ["all_core_products"]
    return wide[ordered].sort_values(["site", "year"]).reset_index(drop=True)


def build_common_aop_years(site_year: pd.DataFrame) -> pd.DataFrame:
    """Summarize years in which all four sites have core AOP products."""
    aop_cols = ["aop_hyperspectral", "aop_rgb", "aop_chm"]
    if site_year.empty:
        return pd.DataFrame(columns=["year"] + aop_cols + ["all_four_sites"])

    temp = site_year.copy()
    temp["aop_complete"] = temp[aop_cols].all(axis=1)

    summary = (
        temp.groupby("year", as_index=False)
        .agg(
            sites_with_core_aop=("aop_complete", "sum"),
        )
    )
    summary["all_four_sites"] = summary["sites_with_core_aop"] == len(SITES)
    return summary.sort_values("year").reset_index(drop=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    tables_dir = project_root / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    monthly = build_availability_table()
    monthly_path = tables_dir / "neon_product_availability.csv"
    monthly.to_csv(monthly_path, index=False)

    site_year = build_site_year_table(monthly)
    site_year_path = tables_dir / "neon_site_year_availability.csv"
    site_year.to_csv(site_year_path, index=False)

    common_aop = build_common_aop_years(site_year)
    common_aop_path = tables_dir / "neon_common_aop_years.csv"
    common_aop.to_csv(common_aop_path, index=False)

    print("\nCreated:")
    print(f"  {monthly_path}")
    print(f"  {site_year_path}")
    print(f"  {common_aop_path}")

    if not site_year.empty:
        print("\nSite-years with all core products available:")
        core = site_year[site_year["all_core_products"]]
        if core.empty:
            print("  None found in the current technical-availability inventory.")
        else:
            print(core.to_string(index=False))

    print("\nCommon AOP availability across all four sites:")
    if common_aop.empty:
        print("  No AOP summary available.")
    else:
        print(common_aop[common_aop["all_four_sites"]].to_string(index=False))

    print(
        "\nIMPORTANT: This is technical availability only. Before selecting "
        "manuscript years, we still need to check actual AOP acquisition dates, "
        "field sampling dates, data-quality flags, flux periods, and spatial "
        "compatibility/footprints."
    )


if __name__ == "__main__":
    main()
