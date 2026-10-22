#!/usr/bin/env python
"""
02_check_temporal_overlap.py

Describe temporal relationships among NEON AOP, field, and flux observations
for the four candidate forest sites. This script is a SCREENING/INVENTORY step.
It does not impose a universal "valid" temporal window and does not download data.

Outputs:
  results/tables/neon_temporal_overlap.csv
  results/tables/neon_aop_candidate_months.csv

The script reports:
- exact AOP file availability in each AOP month
- field-product months available in the same year and within a configurable
  month window around the AOP month
- nearest field month and month distance
- flux file availability in AOP month and adjacent months
- a transparent temporal category based only on month distance

Scientific matching rules should be decided after inspecting the actual
collection/sampling dates from the downloaded field tables and the AOP flight
metadata. NEON plant diversity is generally sampled annually around peak
greenness, while vegetation-structure sampling has its own temporal design.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://data.neonscience.org/api/v0"
SITES = ["SCBI", "HARV", "BART", "MLBS"]

AOP_PRODUCTS = {
    "aop_hyperspectral_bidirectional": "DP3.30006.002",
    "aop_hyperspectral_directional": "DP3.30006.001",
    "aop_rgb": "DP3.30010.001",
    "aop_chm": "DP3.30015.001",
}

FIELD_PRODUCTS = {
    "plant_diversity": "DP1.10058.001",
    "vegetation_structure": "DP1.10098.001",
}

FLUX_PRODUCT = "DP4.00200.001"

DEFAULT_AVAILABILITY = Path("results/tables/neon_product_availability.csv")
DEFAULT_OUTPUT = Path("results/tables/neon_temporal_overlap.csv")
DEFAULT_AOP_SUMMARY = Path("results/tables/neon_aop_candidate_months.csv")


def get_token() -> str:
    token = os.environ.get("NEON_TOKEN")
    if not token:
        raise RuntimeError(
            "NEON_TOKEN is not available in this terminal. "
            "Activate cv4eco-2026 and set $env:NEON_TOKEN first."
        )
    return token


def api_get(
    session: requests.Session,
    path: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = f"{BASE_URL}/{path.lstrip('/')}"
    response = session.get(url, params=params, timeout=60)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or "data" not in payload:
        raise RuntimeError(f"Unexpected NEON API response from {url}")
    data = payload["data"]
    return data if isinstance(data, dict) else {}


def load_availability(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run 01_check_neon_availability.py first."
        )

    df = pd.read_csv(path)
    required = {"site", "product_id", "year_month", "year"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Availability file is missing columns: {sorted(missing)}")

    df = df.copy()
    df["site"] = df["site"].astype(str)
    df["product_id"] = df["product_id"].astype(str)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["year_month"] = df["year_month"].astype(str)
    df["ym"] = pd.to_datetime(
        df["year_month"].replace({"<NA>": None}),
        format="%Y-%m",
        errors="coerce",
    )
    return df[df["site"].isin(SITES)].dropna(subset=["ym"]).copy()


def candidate_aop_months(availability: pd.DataFrame) -> pd.DataFrame:
    product_ids = set(AOP_PRODUCTS.values())
    aop = availability[availability["product_id"].isin(product_ids)].copy()
    rows: list[dict[str, Any]] = []

    for (site, ym), group in aop.groupby(["site", "ym"]):
        products = set(group["product_id"])
        has_hyper = bool(
            {
                AOP_PRODUCTS["aop_hyperspectral_bidirectional"],
                AOP_PRODUCTS["aop_hyperspectral_directional"],
            }
            & products
        )
        has_rgb = AOP_PRODUCTS["aop_rgb"] in products
        has_chm = AOP_PRODUCTS["aop_chm"] in products

        if not (has_hyper and has_rgb and has_chm):
            continue

        if AOP_PRODUCTS["aop_hyperspectral_bidirectional"] in products:
            hyper_product = AOP_PRODUCTS["aop_hyperspectral_bidirectional"]
        else:
            hyper_product = AOP_PRODUCTS["aop_hyperspectral_directional"]

        rows.append(
            {
                "site": site,
                "year": int(ym.year),
                "aop_month": ym.strftime("%Y-%m"),
                "aop_date_anchor": ym,
                "hyperspectral_product": hyper_product,
                "hyperspectral_available": True,
                "rgb_available": has_rgb,
                "chm_available": has_chm,
                "all_core_aop": True,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["site", "aop_date_anchor"]).reset_index(drop=True)


def query_files(
    session: requests.Session,
    product: str,
    site: str,
    ym: pd.Timestamp,
    release: str = "RELEASE-2026",
    include_provisional: bool = False,
) -> dict[str, Any]:
    params: dict[str, Any] = {"release": release}
    if include_provisional:
        params["includeProvisional"] = "true"

    path = f"data/{product}/{site}/{ym.strftime('%Y-%m')}"
    try:
        return api_get(session, path, params=params)
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status in {400, 404}:
            return {}
        raise


def file_summary(data: dict[str, Any]) -> tuple[bool, int, int]:
    files = data.get("files") or []
    packages = data.get("packages") or []
    total_bytes = 0
    for item in files:
        try:
            total_bytes += int(item.get("size") or 0)
        except (TypeError, ValueError):
            pass
    return bool(files or packages), len(files), total_bytes


def bytes_to_gb(value: int) -> float:
    return value / (1024 ** 3)


def month_distance(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return abs((a.year - b.year) * 12 + (a.month - b.month))


def temporal_category(delta_months: int | None) -> str:
    if delta_months is None:
        return "no_field_observation_in_window"
    if delta_months == 0:
        return "same_month"
    if delta_months == 1:
        return "adjacent_month"
    if delta_months <= 3:
        return "within_3_months"
    if delta_months <= 6:
        return "within_6_months"
    return "same_year_but_farther"


def field_candidates(
    availability: pd.DataFrame,
    site: str,
    target: pd.Timestamp,
    product_id: str,
    window_months: int,
) -> list[tuple[pd.Timestamp, int]]:
    subset = availability[
        (availability["site"] == site)
        & (availability["product_id"] == product_id)
    ].copy()

    if subset.empty:
        return []

    values: list[tuple[pd.Timestamp, int]] = []
    for ym in subset["ym"].drop_duplicates():
        ts = pd.Timestamp(ym)
        delta = month_distance(ts, target)
        if delta <= window_months:
            values.append((ts, delta))

    values.sort(key=lambda item: (item[1], item[0]))
    return values


def available_months_in_year(
    availability: pd.DataFrame,
    site: str,
    target_year: int,
    product_id: str,
) -> list[pd.Timestamp]:
    subset = availability[
        (availability["site"] == site)
        & (availability["product_id"] == product_id)
        & (availability["year"] == target_year)
    ]
    return sorted(pd.Timestamp(x) for x in subset["ym"].drop_duplicates())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Describe temporal overlap without imposing a universal validity window."
    )
    parser.add_argument("--availability", type=Path, default=DEFAULT_AVAILABILITY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--aop-output", type=Path, default=DEFAULT_AOP_SUMMARY)
    parser.add_argument(
        "--field-window-months",
        type=int,
        default=6,
        help="Search this many months before/after each AOP month for field-product availability.",
    )
    parser.add_argument(
        "--release",
        default="RELEASE-2026",
        help="NEON data release to query for actual files.",
    )
    parser.add_argument(
        "--include-provisional",
        action="store_true",
        help="Also include provisional data when querying actual files.",
    )
    args = parser.parse_args()

    availability = load_availability(args.availability)
    aop = candidate_aop_months(availability)
    if aop.empty:
        raise RuntimeError("No site-months with all three core AOP product families were found.")

    args.aop_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    aop.drop(columns=["aop_date_anchor"]).to_csv(args.aop_output, index=False)

    token = get_token()
    session = requests.Session()
    session.headers.update(
        {
            "X-API-Token": token,
            "User-Agent": "neon-ecofunction-cv-2026",
        }
    )

    rows: list[dict[str, Any]] = []

    for record in aop.itertuples(index=False):
        site = record.site
        target = pd.Timestamp(record.aop_date_anchor)
        print(f"Checking temporal relationships for {site} {record.aop_month} ...")

        # Verify actual AOP files in the AOP month.
        hyper_bidir = query_files(
            session,
            AOP_PRODUCTS["aop_hyperspectral_bidirectional"],
            site,
            target,
            release=args.release,
            include_provisional=args.include_provisional,
        )
        hyper_dir = query_files(
            session,
            AOP_PRODUCTS["aop_hyperspectral_directional"],
            site,
            target,
            release=args.release,
            include_provisional=args.include_provisional,
        )
        rgb = query_files(
            session,
            AOP_PRODUCTS["aop_rgb"],
            site,
            target,
            release=args.release,
            include_provisional=args.include_provisional,
        )
        chm = query_files(
            session,
            AOP_PRODUCTS["aop_chm"],
            site,
            target,
            release=args.release,
            include_provisional=args.include_provisional,
        )

        hyper_bidir_ok, hyper_bidir_n, hyper_bidir_bytes = file_summary(hyper_bidir)
        hyper_dir_ok, hyper_dir_n, hyper_dir_bytes = file_summary(hyper_dir)
        rgb_ok, rgb_n, rgb_bytes = file_summary(rgb)
        chm_ok, chm_n, chm_bytes = file_summary(chm)

        hyper_ok = hyper_bidir_ok or hyper_dir_ok
        hyper_product_actual = (
            AOP_PRODUCTS["aop_hyperspectral_bidirectional"]
            if hyper_bidir_ok
            else AOP_PRODUCTS["aop_hyperspectral_directional"]
            if hyper_dir_ok
            else ""
        )

        # Field observations: inspect the availability inventory, but do not
        # treat month-level availability as exact collection dates.
        div_id = FIELD_PRODUCTS["plant_diversity"]
        vst_id = FIELD_PRODUCTS["vegetation_structure"]
        div_candidates = field_candidates(
            availability, site, target, div_id, args.field_window_months
        )
        vst_candidates = field_candidates(
            availability, site, target, vst_id, args.field_window_months
        )

        div_same_year = available_months_in_year(availability, site, target.year, div_id)
        vst_same_year = available_months_in_year(availability, site, target.year, vst_id)

        nearest_div = div_candidates[0] if div_candidates else (None, None)
        nearest_vst = vst_candidates[0] if vst_candidates else (None, None)

        # Flux: report exact month and adjacent-month availability only. We do
        # not interpret presence of a file as sufficient temporal alignment.
        flux_checks: dict[str, bool] = {}
        flux_counts: dict[str, int] = {}
        flux_sizes: dict[str, float] = {}
        for offset in (-1, 0, 1):
            adj = target + pd.DateOffset(months=offset)
            flux_data = query_files(
                session,
                FLUX_PRODUCT,
                site,
                adj,
                release=args.release,
                include_provisional=args.include_provisional,
            )
            ok, nfiles, nbytes = file_summary(flux_data)
            key = adj.strftime("%Y-%m")
            flux_checks[key] = ok
            flux_counts[key] = nfiles
            flux_sizes[key] = round(bytes_to_gb(nbytes), 4)

        rows.append(
            {
                "site": site,
                "aop_month": record.aop_month,
                "aop_hyperspectral_product_declared": record.hyperspectral_product,
                "aop_hyperspectral_product_actual": hyper_product_actual,
                "aop_hyperspectral_files_ok": hyper_ok,
                "aop_hyperspectral_bidirectional_files": hyper_bidir_n,
                "aop_hyperspectral_directional_files": hyper_dir_n,
                "aop_rgb_files_ok": rgb_ok,
                "aop_rgb_file_count": rgb_n,
                "aop_chm_files_ok": chm_ok,
                "aop_chm_file_count": chm_n,
                "plant_diversity_nearest_month": (
                    nearest_div[0].strftime("%Y-%m") if nearest_div[0] is not None else ""
                ),
                "plant_diversity_month_distance": nearest_div[1],
                "plant_diversity_temporal_category": temporal_category(nearest_div[1]),
                "plant_diversity_candidate_months_within_window": ";".join(
                    ts.strftime("%Y-%m") for ts, _ in div_candidates
                ),
                "plant_diversity_same_year_months": ";".join(
                    ts.strftime("%Y-%m") for ts in div_same_year
                ),
                "vegetation_structure_nearest_month": (
                    nearest_vst[0].strftime("%Y-%m") if nearest_vst[0] is not None else ""
                ),
                "vegetation_structure_month_distance": nearest_vst[1],
                "vegetation_structure_temporal_category": temporal_category(nearest_vst[1]),
                "vegetation_structure_candidate_months_within_window": ";".join(
                    ts.strftime("%Y-%m") for ts, _ in vst_candidates
                ),
                "vegetation_structure_same_year_months": ";".join(
                    ts.strftime("%Y-%m") for ts in vst_same_year
                ),
                "flux_minus1_month_ok": flux_checks[
                    (target - pd.DateOffset(months=1)).strftime("%Y-%m")
                ],
                "flux_month_ok": flux_checks[target.strftime("%Y-%m")],
                "flux_plus1_month_ok": flux_checks[
                    (target + pd.DateOffset(months=1)).strftime("%Y-%m")
                ],
                "flux_minus1_month_size_gb": flux_sizes[
                    (target - pd.DateOffset(months=1)).strftime("%Y-%m")
                ],
                "flux_month_size_gb": flux_sizes[target.strftime("%Y-%m")],
                "flux_plus1_month_size_gb": flux_sizes[
                    (target + pd.DateOffset(months=1)).strftime("%Y-%m")
                ],
                "notes": (
                    "Month-level screening only; exact field collection dates and AOP acquisition dates "
                    "must be checked from downloaded metadata/tables before defining the scientific match."
                ),
            }
        )

    result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False)

    print("\nWrote:")
    print(f"  {args.aop_output}")
    print(f"  {args.output}")
    print("\nAOP candidate months carried forward:")
    print(aop[["site", "aop_month", "hyperspectral_product"]].to_string(index=False))


if __name__ == "__main__":
    main()
