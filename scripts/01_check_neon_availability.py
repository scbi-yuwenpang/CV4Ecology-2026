"""Inventory current NEON product availability for the project sites.

This script does NOT download large data files. It queries the NEON Data API
Products endpoint and writes month- and year-level availability tables.

Project sites:
    SCBI, HARV, BART, MLBS

Core products:
    AOP hyperspectral reflectance (.002 current bidirectional product and
    .001 directional product for earlier/pre-reprocessing observations)
    AOP RGB imagery
    AOP canopy height model
    Plant presence and percent cover
    Vegetation structure
    Eddy covariance
    Flux footprint characteristics

Outputs:
    results/tables/neon_product_availability.csv
    results/tables/neon_year_overlap.csv

NEON documentation:
    https://data.neonscience.org/data-api/endpoints/products/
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

# Keep the product families explicit so the manuscript data provenance is clear.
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
    "eddy_covariance": {
        "product_id": "DP4.00200.001",
        "role": "ecosystem_function",
    },
    "flux_footprint": {
        "product_id": "DP4.00201.001",
        "role": "flux_spatial_matching",
    },
}


def get_headers() -> dict[str, str]:
    """Use the token when present, but keep the products query public-compatible."""
    token = os.environ.get("NEON_TOKEN")
    headers = {"Accept": "application/json"}
    if token:
        headers["X-API-Token"] = token
    return headers


def fetch_product(product_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch a single product record from the NEON Products endpoint."""
    url = f"{BASE_URL}/products/{product_id}"
    response = requests.get(url, headers=get_headers(), timeout=60)
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}: {response.text[:200]}"
    payload = response.json()
    return payload.get("data"), None


def parse_site_months(
    product_id: str,
    product_name: str,
    role: str,
    site: str,
    product_record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract monthly availability for one product/site pair."""
    site_records = product_record.get("siteCodes", [])
    for site_record in site_records:
        if site_record.get("siteCode") == site:
            months = site_record.get("availableMonths", []) or []
            return [
                {
                    "site": site,
                    "product_name": product_name,
                    "product_id": product_id,
                    "role": role,
                    "year_month": month,
                    "year": int(month[:4]),
                    "status": "available",
                }
                for month in months
                if START_YEAR <= int(month[:4]) <= END_YEAR
            ]

    return [
        {
            "site": site,
            "product_name": product_name,
            "product_id": product_id,
            "role": role,
            "year_month": pd.NA,
            "year": pd.NA,
            "status": "no_site_record",
        }
    ]


def build_availability_table() -> pd.DataFrame:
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
                        "status": f"query_error: {error}",
                    }
                )
            continue

        for site in SITES:
            rows.extend(
                parse_site_months(
                    product_id,
                    product_name,
                    role,
                    site,
                    product_record or {},
                )
            )

    return pd.DataFrame(rows)


def build_year_overlap(monthly: pd.DataFrame) -> pd.DataFrame:
    """Create a site-year table showing which core products are available."""
    available = monthly[monthly["status"] == "available"].copy()
    available["year"] = available["year"].astype(int)

    # Collapse the two hyperspectral revisions into one project-level indicator.
    available["analysis_product"] = available["product_name"]
    available.loc[
        available["product_name"].isin(
            ["aop_hyperspectral_bidirectional", "aop_hyperspectral_directional"]
        ),
        "analysis_product",
    ] = "aop_hyperspectral"

    year_product = (
        available[["site", "year", "analysis_product"]]
        .drop_duplicates()
        .assign(available=True)
    )

    wide = year_product.pivot_table(
        index=["site", "year"],
        columns="analysis_product",
        values="available",
        aggfunc="max",
        fill_value=False,
    ).reset_index()

    expected = [
        "aop_hyperspectral",
        "aop_rgb",
        "aop_chm",
        "plant_diversity",
        "vegetation_structure",
        "eddy_covariance",
        "flux_footprint",
    ]
    for col in expected:
        if col not in wide.columns:
            wide[col] = False

    wide["all_core_products"] = wide[expected].all(axis=1)

    ordered = ["site", "year"] + expected + ["all_core_products"]
    return wide[ordered].sort_values(["site", "year"]).reset_index(drop=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    tables_dir = project_root / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    monthly = build_availability_table()
    monthly_path = tables_dir / "neon_product_availability.csv"
    monthly.to_csv(monthly_path, index=False)

    overlap = build_year_overlap(monthly)
    overlap_path = tables_dir / "neon_year_overlap.csv"
    overlap.to_csv(overlap_path, index=False)

    print("\nCreated:")
    print(f"  {monthly_path}")
    print(f"  {overlap_path}")

    print("\nYears with all core products available:")
    core = overlap[overlap["all_core_products"]]
    if core.empty:
        print("  None found in the current product inventory.")
    else:
        print(core.to_string(index=False))

    print(
        "\nNote: monthly product availability does not by itself establish temporal "
        "or ecological compatibility among datasets. AOP acquisition dates, field "
        "sampling dates, flux periods, provisional/released status, and spatial "
        "footprints still need to be checked before downloading final data."
    )


if __name__ == "__main__":
    main()
