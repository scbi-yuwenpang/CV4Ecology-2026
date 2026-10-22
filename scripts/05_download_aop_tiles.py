"""
05_download_aop_tiles.py

Targeted acquisition of NEON AOP tiles identified in Step 04.

Input
-----
results/tables/aop_download_manifest.csv

Output
------
Raw AOP data:
    data/raw/aop/

Download log:
    results/tables/aop_download_log.csv

Important
---------
- Downloads ONLY AOP tiles listed in the Step 05 manifest.
- Preserves product IDs exactly, including:
    DP3.30006.001 Hyperspectral
    DP3.30006.002 Hyperspectral
    DP3.30010.001 RGB
    DP3.30015.001 CHM
- Uses site + year + product + UTM tile coordinates.
- Includes provisional data.
- Skips files already downloaded.
- Large raw AOP data remain outside Git tracking.

Examples
--------
Dry-run CHM:
    python scripts/05_download_aop_tiles.py \
        --product DP3.30015.001 \
        --dry-run

Download CHM:
    python scripts/05_download_aop_tiles.py \
        --product DP3.30015.001

Download one site:
    python scripts/05_download_aop_tiles.py \
        --site BART \
        --product DP3.30015.001

Download all manifest products:
    python scripts/05_download_aop_tiles.py
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
import neonutilities as nu


# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

INCLUDE_PROVISIONAL = True
CHECK_SIZE = False
SKIP_IF_EXISTS = True
OVERWRITE = "no"


REQUIRED_MANIFEST_COLUMNS = [
    "site",
    "year",
    "product_id",
    "tile_id",
    "tile_easting",
    "tile_northing",
]


LOG_COLUMNS = [
    "run_id",
    "started_at_utc",
    "finished_at_utc",
    "site",
    "year",
    "product_id",
    "candidate_months",
    "n_requested_tiles",
    "status",
    "message",
]


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

def load_paths(config_path: Path) -> dict:
    """Read machine-specific project paths."""

    if not config_path.exists():
        raise FileNotFoundError(
            f"Local path configuration not found:\n{config_path}"
        )

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------

def load_manifest(manifest_path: Path) -> pd.DataFrame:
    """Load and validate the AOP acquisition manifest."""

    if not manifest_path.exists():
        raise FileNotFoundError(
            "AOP download manifest not found:\n"
            f"{manifest_path}\n\n"
            "Create it first from the Step 04 QC-enriched "
            "tile-match table."
        )

    manifest = pd.read_csv(manifest_path)

    missing = [
        col
        for col in REQUIRED_MANIFEST_COLUMNS
        if col not in manifest.columns
    ]

    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {missing}\n"
            f"Available columns: {list(manifest.columns)}"
        )

    manifest = manifest.copy()

    manifest["site"] = (
        manifest["site"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    manifest["year"] = pd.to_numeric(
        manifest["year"],
        errors="raise",
    ).astype(int)

    manifest["tile_easting"] = pd.to_numeric(
        manifest["tile_easting"],
        errors="raise",
    ).astype(int)

    manifest["tile_northing"] = pd.to_numeric(
        manifest["tile_northing"],
        errors="raise",
    ).astype(int)

    # Manifest should contain one row per unique
    # site × year × product × tile.
    manifest = (
        manifest
        .drop_duplicates(
            subset=[
                "site",
                "year",
                "product_id",
                "tile_easting",
                "tile_northing",
            ]
        )
        .reset_index(drop=True)
    )

    return manifest


# ---------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------

def filter_manifest(
    manifest: pd.DataFrame,
    sites: list[str] | None,
    products: list[str] | None,
    years: list[int] | None,
) -> pd.DataFrame:
    """Apply optional command-line filters."""

    selected = manifest.copy()

    if sites:
        sites = [x.upper() for x in sites]

        selected = selected.loc[
            selected["site"].isin(sites)
        ]

    if products:
        selected = selected.loc[
            selected["product_id"].isin(products)
        ]

    if years:
        selected = selected.loc[
            selected["year"].isin(years)
        ]

    return selected.reset_index(drop=True)


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

def append_log(
    row: dict,
    log_path: Path,
) -> None:
    """
    Append one download-group result immediately.

    Writing after every group protects the log if a long download
    session is interrupted.
    """

    log_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_df = pd.DataFrame(
        [row],
        columns=LOG_COLUMNS,
    )

    write_header = not log_path.exists()

    log_df.to_csv(
        log_path,
        mode="a",
        header=write_header,
        index=False,
    )


# ---------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------

def candidate_month_string(
    group: pd.DataFrame,
) -> str:
    """Retain Step 02/04 candidate-month provenance."""

    if "candidate_months" not in group.columns:
        return ""

    months = (
        group["candidate_months"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    unique_months = set()

    for value in months:
        for month in value.split(";"):
            month = month.strip()

            if month:
                unique_months.add(month)

    return ";".join(sorted(unique_months))


def get_unique_tiles(
    group: pd.DataFrame,
) -> pd.DataFrame:
    """Return unique UTM tile coordinate pairs."""

    return (
        group[
            [
                "tile_id",
                "tile_easting",
                "tile_northing",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "tile_easting",
                "tile_northing",
            ]
        )
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------
# Main download operation
# ---------------------------------------------------------------------

def download_group(
    group: pd.DataFrame,
    token: str,
    savepath: Path,
    run_id: str,
    log_path: Path,
    dry_run: bool = False,
) -> None:
    """
    Download one site × year × product group.
    """

    site = str(group["site"].iloc[0])
    year = int(group["year"].iloc[0])
    product_id = str(group["product_id"].iloc[0])

    tiles = get_unique_tiles(group)

    eastings = (
        tiles["tile_easting"]
        .astype(int)
        .tolist()
    )

    northings = (
        tiles["tile_northing"]
        .astype(int)
        .tolist()
    )

    months = candidate_month_string(group)

    started = datetime.now(timezone.utc)

    print("\n" + "=" * 70)

    print(
        f"{site} | {year} | {product_id}"
    )

    if months:
        print(
            f"Candidate month(s): {months}"
        )

    print(
        f"Requested tiles: {len(tiles)}"
    )

    if dry_run:

        print("DRY RUN — no download performed.")

        append_log(
            {
                "run_id": run_id,
                "started_at_utc": started.isoformat(),
                "finished_at_utc": (
                    datetime.now(timezone.utc).isoformat()
                ),
                "site": site,
                "year": year,
                "product_id": product_id,
                "candidate_months": months,
                "n_requested_tiles": len(tiles),
                "status": "dry_run",
                "message": "",
            },
            log_path,
        )

        return

    try:

        nu.by_tile_aop(
            dpid=product_id,
            site=site,
            year=year,
            easting=eastings,
            northing=northings,
            savepath=str(savepath),
            token=token,
            include_provisional=INCLUDE_PROVISIONAL,
            check_size=CHECK_SIZE,
            skip_if_exists=SKIP_IF_EXISTS,
            overwrite=OVERWRITE,
        )

        status = "completed"
        message = ""

        print("Download call completed.")

    except Exception as exc:

        status = "failed"

        message = (
            f"{type(exc).__name__}: {exc}"
        )

        print(
            f"ERROR: {message}"
        )

    finally:

        finished = datetime.now(timezone.utc)

        append_log(
            {
                "run_id": run_id,
                "started_at_utc": started.isoformat(),
                "finished_at_utc": finished.isoformat(),
                "site": site,
                "year": year,
                "product_id": product_id,
                "candidate_months": months,
                "n_requested_tiles": len(tiles),
                "status": status,
                "message": message,
            },
            log_path,
        )


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Download targeted NEON AOP tiles from the "
            "Step 05 acquisition manifest."
        )
    )

    parser.add_argument(
        "--site",
        action="append",
        help=(
            "Optional NEON site filter. "
            "Can be supplied more than once."
        ),
    )

    parser.add_argument(
        "--product",
        action="append",
        help=(
            "Optional NEON product filter. "
            "Can be supplied more than once."
        ),
    )

    parser.add_argument(
        "--year",
        action="append",
        type=int,
        help=(
            "Optional year filter. "
            "Can be supplied more than once."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Show acquisition groups without "
            "downloading files."
        ),
    )

    parser.add_argument(
        "--max-groups",
        type=int,
        default=None,
        help=(
            "Optional maximum number of "
            "site-year-product groups to process."
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    args = parse_args()

    # --------------------------------------------------------------
    # Project paths
    # --------------------------------------------------------------

    project_root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    config_path = (
        project_root
        / "configs"
        / "paths.local.yml"
    )

    paths = load_paths(config_path)

    data_root = Path(
        paths["data_root"]
    )

    manifest_path = (
        project_root
        / "results"
        / "tables"
        / "aop_download_manifest.csv"
    )

    log_path = (
        project_root
        / "results"
        / "tables"
        / "aop_download_log.csv"
    )

    savepath = (
        data_root
        / "raw"
        / "aop"
    )

    savepath.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------------
    # Environment
    # --------------------------------------------------------------

    token = os.environ.get(
        "NEON_TOKEN"
    )

    if not token:
        raise EnvironmentError(
            "NEON_TOKEN is not available.\n"
            "Set the token in the same PowerShell "
            "session before running this script."
        )

    print(
        "neonutilities imported successfully."    
    )

    print(
        f"AOP save directory:\n{savepath}"
    )

    # --------------------------------------------------------------
    # Manifest
    # --------------------------------------------------------------

    manifest = load_manifest(
        manifest_path
    )

    print(
        f"\nManifest targets: "
        f"{len(manifest):,}"
    )

    selected = filter_manifest(
        manifest=manifest,
        sites=args.site,
        products=args.product,
        years=args.year,
    )

    if selected.empty:
        raise ValueError(
            "No manifest rows remain after "
            "applying the requested filters."
        )

    # --------------------------------------------------------------
    # Acquisition groups
    # --------------------------------------------------------------

    group_cols = [
        "site",
        "year",
        "product_id",
    ]

    grouped = list(
        selected.groupby(
            group_cols,
            sort=True,
        )
    )

    if args.max_groups is not None:
        grouped = grouped[
            :args.max_groups
        ]

    total_tiles = sum(
        len(get_unique_tiles(group))
        for _, group in grouped
    )

    print(
        f"Selected acquisition groups: "
        f"{len(grouped)}"
    )

    print(
        f"Selected product-specific tiles: "
        f"{total_tiles:,}"
    )

    if args.dry_run:
        print(
            "\nDRY RUN ENABLED — "
            "no files will be downloaded."
        )

    # --------------------------------------------------------------
    # Run identifier
    # --------------------------------------------------------------

    run_id = (
        datetime.now(timezone.utc)
        .strftime("%Y%m%dT%H%M%SZ")
    )

    # --------------------------------------------------------------
    # Download
    # --------------------------------------------------------------

    for _, group in grouped:

        download_group(
            group=group,
            token=token,
            savepath=savepath,
            run_id=run_id,
            log_path=log_path,
            dry_run=args.dry_run,
        )

    # --------------------------------------------------------------
    # Finish
    # --------------------------------------------------------------

    print("\n" + "=" * 70)

    print("Step 05 acquisition run complete.")

    print(
        f"Download log:\n{log_path}"
    )


if __name__ == "__main__":
    main()