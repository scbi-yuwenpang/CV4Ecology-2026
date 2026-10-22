"""
04_match_tos_plots_to_aop_tiles.py

Match authoritative NEON TOS plot polygons to actual available
1-km NEON AOP tiles.

Inputs
------
results/tables/neon_aop_candidate_months.csv
data/interim/field_spatial/tos_polygons.gpkg
data/interim/field_spatial/tos_centroids.gpkg
configs/paths.local.yml
NEON API via neonutilities

Outputs
-------
results/tables/tos_aop_tile_matches.csv
results/tables/tos_aop_tile_summary.csv

Important
---------
- Does NOT download AOP imagery.
- Uses TOS polygons for authoritative spatial matching.
- Uses TOS centroids only for QC.
- Preserves AOP product IDs, including DP3.30006.001 vs .002.
"""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml
import neonutilities as nu
from shapely.geometry import box


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

TARGET_SITES = {"SCBI", "HARV", "BART", "MLBS"}
TILE_SIZE_M = 1000

SPATIAL_KEY_COLS = [
    "project_site",
    "plotID",
    "pointID",
    "plotType",
    "subtype",
    "subSpec",
    "plotSize",
    "plotDim",
]


def add_spatial_unit_id(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Create a stable identifier for each protocol-specific TOS spatial unit.

    Important:
    - Does not alter the original TOS attribute columns.
    - plotID alone is NOT unique because a plot can contain multiple
      protocol-specific geometries.
    """

    gdf = gdf.copy()

    missing = [
        col for col in SPATIAL_KEY_COLS
        if col not in gdf.columns
    ]

    if missing:
        raise ValueError(
            f"Cannot build spatial_unit_id. "
            f"Missing columns: {missing}"
        )

    key_df = gdf[SPATIAL_KEY_COLS].copy()

    for col in SPATIAL_KEY_COLS:
        key_df[col] = (
            key_df[col]
            .astype("string")
            .fillna("")
            .str.strip()
        )

    gdf["spatial_unit_id"] = (
        key_df
        .astype(str)
        .agg("|".join, axis=1)
    )

    return gdf

def load_paths(config_path: Path) -> dict:
    """Load machine-specific local paths."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def first_existing_column(
    df: pd.DataFrame,
    candidates: list[str],
    required: bool = True,
) -> str | None:
    """Return the first matching column name."""
    for col in candidates:
        if col in df.columns:
            return col

    if required:
        raise ValueError(
            f"None of the expected columns were found: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def normalize_candidate_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand the existing Step 02 candidate-month table into one row per
    site × year × AOP month × AOP product.

    Expected Step 02 columns
    'neon_aop_candidate_months.csv'
    ------------------------
    site
    year
    aop_month
    hyperspectral_product
    hyperspectral_available
    rgb_available
    chm_available
    all_core_aop

    Important
    ---------
    Preserve the exact hyperspectral product version recorded in
    'hyperspectral_product' (e.g. DP3.30006.001 vs DP3.30006.002).
    """

    required_cols = [
        "site",
        "year",
        "aop_month",
        "hyperspectral_product",
        "hyperspectral_available",
        "rgb_available",
        "chm_available",
    ]

    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(
            f"Candidate table is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df.copy()

    df["site"] = df["site"].astype(str).str.upper()

    df = df.loc[
        df["site"].isin(TARGET_SITES)
    ].copy()

    df["year"] = pd.to_numeric(
        df["year"],
        errors="raise",
    ).astype(int)

    df["aop_month"] = (
        df["aop_month"]
        .astype(str)
        .str[:7]
    )

    # --------------------------------------------------------------
    # Normalize availability flags
    # Handles bools, 0/1, and common string representations.
    # --------------------------------------------------------------

    def as_bool(series: pd.Series) -> pd.Series:
        if series.dtype == bool:
            return series

        return (
            series.astype(str)
            .str.strip()
            .str.lower()
            .isin(["true", "1", "yes", "y"])
        )

    df["hyperspectral_available"] = as_bool(
        df["hyperspectral_available"]
    )
    df["rgb_available"] = as_bool(
        df["rgb_available"]
    )
    df["chm_available"] = as_bool(
        df["chm_available"]
    )

    # --------------------------------------------------------------
    # Expand one acquisition row into product-specific rows.
    # --------------------------------------------------------------

    records = []

    for _, row in df.iterrows():

        base = {
            "site": row["site"],
            "year": row["year"],
            "aop_month": row["aop_month"],
        }

        # Hyperspectral
        # Preserve exact .001 / .002 product recorded by Step 02.
        hs_product = row["hyperspectral_product"]

        if (
            row["hyperspectral_available"]
            and pd.notna(hs_product)
            and str(hs_product).strip()
        ):
            records.append(
                {
                    **base,
                    "product_id": str(hs_product).strip(),
                    "product_role": "hyperspectral",
                }
            )

        # RGB
        if row["rgb_available"]:
            records.append(
                {
                    **base,
                    "product_id": "DP3.30010.001",
                    "product_role": "rgb",
                }
            )

        # Canopy height model
        if row["chm_available"]:
            records.append(
                {
                    **base,
                    "product_id": "DP3.30015.001",
                    "product_role": "chm",
                }
            )

    out = pd.DataFrame(records)

    if out.empty:
        raise ValueError(
            "No available AOP products were generated from "
            "neon_aop_candidate_months.csv."
        )

    out = (
        out
        .drop_duplicates(
            subset=[
                "site",
                "year",
                "aop_month",
                "product_id",
            ]
        )
        .sort_values(
            [
                "site",
                "year",
                "aop_month",
                "product_role",
                "product_id",
            ]
        )
        .reset_index(drop=True)
    )

    return out

# ---------------------------------------------------------------------
# AOP tile metadata
# ---------------------------------------------------------------------

def normalize_tile_extents(extents) -> pd.DataFrame:
    """
    Convert neonutilities get_aop_tile_extents output into:
        tile_easting
        tile_northing

    neonutilities normally returns coordinate pairs, but this function
    keeps the conversion explicit and fails rather than silently guessing.
    """

    if isinstance(extents, pd.DataFrame):
        temp = extents.copy()

        easting_col = first_existing_column(
            temp,
            ["easting", "Easting", "x", "utm_easting"],
        )
        northing_col = first_existing_column(
            temp,
            ["northing", "Northing", "y", "utm_northing"],
        )

        tiles = temp[[easting_col, northing_col]].copy()
        tiles.columns = ["tile_easting", "tile_northing"]

    else:
        try:
            tiles = pd.DataFrame(
                list(extents),
                columns=["tile_easting", "tile_northing"],
            )
        except Exception as exc:
            raise TypeError(
                "Unexpected output from "
                "neonutilities.get_aop_tile_extents(). "
                "Inspect the live return object before modifying assumptions."
            ) from exc

    tiles["tile_easting"] = pd.to_numeric(
        tiles["tile_easting"], errors="raise"
    ).astype(int)

    tiles["tile_northing"] = pd.to_numeric(
        tiles["tile_northing"], errors="raise"
    ).astype(int)

    return (
        tiles
        .drop_duplicates()
        .sort_values(["tile_easting", "tile_northing"])
        .reset_index(drop=True)
    )


def get_available_tiles(
    product_id: str,
    site: str,
    year: int,
    token: str,
) -> pd.DataFrame:
    """
    Query available AOP tile coordinates without downloading imagery.
    """

    extents = nu.get_aop_tile_extents(
        product_id,
        site,
        str(year),
        token=token,
    )

    tiles = normalize_tile_extents(extents)

    tiles["site"] = site
    tiles["year"] = year
    tiles["product_id"] = product_id

    return tiles


# ---------------------------------------------------------------------
# Spatial utilities
# ---------------------------------------------------------------------

def get_site_utm_epsg(
    polygons: gpd.GeoDataFrame,
    site: str,
) -> int:
    """
    Determine site UTM EPSG from the authoritative TOS utmZone field.

    Handles values such as:
        19
        "19"
        "19N"
        "UTM 19N"

    All four project sites are in the Northern Hemisphere,
    so EPSG = 32600 + UTM zone.
    """

    site = str(site).strip().upper()

    site_mask = (
        polygons["project_site"]
        .astype(str)
        .str.strip()
        .str.upper()
        .eq(site)
    )

    site_data = polygons.loc[site_mask].copy()

    if site_data.empty:
        raise ValueError(
            f"{site}: no matching TOS polygons found. "
            f"Available project_site values: "
            f"{sorted(polygons['project_site'].dropna().astype(str).unique())}"
        )

    # Preserve original values for diagnostic messages.
    raw_zones = (
        site_data["utmZone"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    # Extract numeric UTM zone from values such as "19N".
    zone_numbers = (
        raw_zones
        .str.extract(r"(\d{1,2})", expand=False)
        .pipe(pd.to_numeric, errors="coerce")
        .dropna()
        .astype(int)
        .unique()
    )

    if len(zone_numbers) != 1:
        raise ValueError(
            f"{site}: expected exactly one UTM zone.\n"
            f"Raw utmZone values: {sorted(raw_zones.unique())}\n"
            f"Parsed zone numbers: {zone_numbers.tolist()}"
        )

    zone = int(zone_numbers[0])

    if not 1 <= zone <= 60:
        raise ValueError(
            f"{site}: invalid UTM zone parsed from TOS data: {zone}"
        )

    epsg = 32600 + zone

    print(
        f"  TOS UTM zone: {zone}N | EPSG:{epsg}"
    )

    return epsg


def tiles_to_geodataframe(
    tiles: pd.DataFrame,
    epsg: int,
) -> gpd.GeoDataFrame:
    """Create 1-km square polygons from SW tile coordinates."""

    geometries = [
        box(
            x,
            y,
            x + TILE_SIZE_M,
            y + TILE_SIZE_M,
        )
        for x, y in zip(
            tiles["tile_easting"],
            tiles["tile_northing"],
        )
    ]

    return gpd.GeoDataFrame(
        tiles.copy(),
        geometry=geometries,
        crs=f"EPSG:{epsg}",
    )


# ---------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------

def match_one_candidate(
    candidate: pd.Series,
    polygons: gpd.GeoDataFrame,
    centroids: gpd.GeoDataFrame,
    token: str,
) -> pd.DataFrame:

    site = candidate["site"]
    year = int(candidate["year"])
    aop_month = candidate["aop_month"]
    product_id = candidate["product_id"]

    print(
        f"Matching {site} | {year} | "
        f"{aop_month} | {product_id}"
    )

    # --------------------------------------------------------------
    # 1. Query actual available AOP tiles
    # --------------------------------------------------------------

    tile_table = get_available_tiles(
        product_id=product_id,
        site=site,
        year=year,
        token=token,
    )

    if tile_table.empty:
        print("  No available tiles returned.")
        return pd.DataFrame()

    # --------------------------------------------------------------
    # 2. Determine authoritative site UTM CRS
    # --------------------------------------------------------------

    epsg = get_site_utm_epsg(polygons, site)

    tile_gdf = tiles_to_geodataframe(tile_table, epsg)

    # --------------------------------------------------------------
    # 3. Prepare TOS polygons
    # --------------------------------------------------------------

    site_polygons = (
        polygons.loc[
            polygons["project_site"] == site
        ]
        .copy()
        .to_crs(epsg=epsg)
    )

    site_centroids = (
        centroids.loc[
            centroids["project_site"] == site
        ]
        .copy()
        .to_crs(epsg=epsg)
    )

    site_centroids = (
        site_centroids.drop_duplicates(
        subset=["spatial_unit_id"],
        keep="first",
    )
    [
        [
            "spatial_unit_id",
            "geometry",
        ]
    ]
    .rename(
        columns={
            "geometry": "centroid_geometry"
        }
        )
    )

    # --------------------------------------------------------------
    # 4. Polygon × tile spatial intersection
    # --------------------------------------------------------------

    joined = gpd.sjoin(
        site_polygons,
        tile_gdf[
            [
                "tile_easting",
                "tile_northing",
                "geometry",
            ]
        ],
        how="inner",
        predicate="intersects",
    )

    if joined.empty:
        print("  No TOS polygons intersect available AOP tiles.")
        return pd.DataFrame()

    # --------------------------------------------------------------
    # 5. Remove boundary-only contacts
    #
    # A polygon merely touching a tile edge should not count as
    # ecological image support.
    # --------------------------------------------------------------

    tile_lookup = tile_gdf.set_index(
        ["tile_easting", "tile_northing"]
    )

    def intersection_area(row):
        tile_geom = tile_lookup.loc[
            (row["tile_easting"], row["tile_northing"]),
            "geometry",
        ]

        return row.geometry.intersection(tile_geom).area

    joined["intersection_area_m2"] = joined.apply(
        intersection_area,
        axis=1,
    )

    joined = joined.loc[
        joined["intersection_area_m2"] > 0
    ].copy()

    joined["plot_area_m2_geom"] = joined.geometry.area

    joined["plot_fraction_in_tile"] = (
        joined["intersection_area_m2"]
        / joined["plot_area_m2_geom"]
    )

    # --------------------------------------------------------------
    # 6. Centroid QC
    # --------------------------------------------------------------

    centroid_dict = dict(
        zip(
            site_centroids["spatial_unit_id"],
            site_centroids["centroid_geometry"],
        )
    )

    def centroid_in_tile(row):
        centroid = centroid_dict.get(row["spatial_unit_id"])

        if centroid is None:
            return pd.NA

        tile_geom = tile_lookup.loc[
            (row["tile_easting"], row["tile_northing"]),
            "geometry",
        ]

        # covers() includes points exactly on the tile boundary.
        return bool(tile_geom.covers(centroid))

    joined["centroid_in_tile"] = joined.apply(
        centroid_in_tile,
        axis=1,
    )

    # --------------------------------------------------------------
    # 7. Add temporal/product metadata
    # --------------------------------------------------------------

    joined["site"] = site
    joined["year"] = year
    joined["aop_month"] = aop_month
    joined["product_id"] = product_id
    joined["utm_epsg"] = epsg

    joined["tile_id"] = (
        joined["tile_easting"].astype(str)
        + "_"
        + joined["tile_northing"].astype(str)
    )

    # Useful contextual TOS attributes if present.
    desired_plot_fields = [
        "site",
        "year",
        "aop_month",
        "product_id",
        "product_role",
        "spatial_unit_id",
        "plotID",
        "pointID",
        "plotType",
        "subtype",
        "subSpec",
        "plotSize",
        "plotDim",
        "tile_id",
        "tile_easting",
        "tile_northing",
        "utm_epsg",
        "intersection_area_m2",
        "plot_area_m2_geom",
        "plot_fraction_in_tile",
        "centroid_in_tile"
    ]

    keep = [
        col for col in desired_plot_fields
        if col in joined.columns
    ]

    return pd.DataFrame(joined[keep])


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():

    project_root = Path(__file__).resolve().parents[1]

    config_path = project_root / "configs" / "paths.local.yml"

    paths = load_paths(config_path)

    # Preserve current project convention:
    # data_root currently equals project_root.
    data_root = Path(paths["data_root"])

    candidate_path = (
        project_root
        / "results"
        / "tables"
        / "neon_aop_candidate_months.csv"
    )

    polygon_path = (
        data_root
        # / "data"
        / "interim"
        / "field_spatial"
        / "tos_polygons.gpkg"
    )

    centroid_path = (
        data_root
        # / "data"
        / "interim"
        / "field_spatial"
        / "tos_centroids.gpkg"
    )

    output_dir = (
        project_root
        / "results"
        / "tables"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    matches_path = (
        output_dir
        / "tos_aop_tile_matches.csv"
    )

    summary_path = (
        output_dir
        / "tos_aop_tile_summary.csv"
    )

    # --------------------------------------------------------------
    # Environment checks
    # --------------------------------------------------------------

    token = os.environ.get("NEON_TOKEN")

    if not token:
        raise EnvironmentError(
            "NEON_TOKEN is not available in this process. "
            "Set it in the same PowerShell session before running."
        )

    print("neonutilities imported successfully")
    # print(f"neonutilities version: {nu.__version__}")

    # --------------------------------------------------------------
    # Read inputs
    # --------------------------------------------------------------

    candidates_raw = pd.read_csv(candidate_path)

    candidates = normalize_candidate_table(
        candidates_raw
    )

    polygons = gpd.read_file(polygon_path)
    centroids = gpd.read_file(centroid_path)

    print(
        f"Candidate combinations: {len(candidates)}"
    )
    print(
        f"TOS polygons: {len(polygons)}"
    )
    print(
        f"TOS centroids: {len(centroids)}"
    )

    # Create protocol-specific spatial-unit identifiers
    polygons = add_spatial_unit_id(polygons)
    centroids = add_spatial_unit_id(centroids)

    print(
        "Polygon spatial units:",
        polygons["spatial_unit_id"].nunique())

    print(
    "Centroid spatial units:",
    centroids["spatial_unit_id"].nunique())   

    # --------------------------------------------------------------
    # Match candidates
    # --------------------------------------------------------------

    all_matches = []

    for _, candidate in candidates.iterrows():

        try:
            matches = match_one_candidate(
                candidate=candidate,
                polygons=polygons,
                centroids=centroids,
                token=token,
            )

            if not matches.empty:
                all_matches.append(matches)

        except Exception as exc:
            print(
                "\nERROR:"
                f"\n  site={candidate['site']}"
                f"\n  year={candidate['year']}"
                f"\n  month={candidate['aop_month']}"
                f"\n  product={candidate['product_id']}"
                f"\n  {type(exc).__name__}: {exc}\n"
            )

            # Fail rather than silently invent API assumptions.
            raise

    if not all_matches:
        raise RuntimeError(
            "No TOS ↔ AOP tile matches were generated."
        )

    matches = pd.concat(
        all_matches,
        ignore_index=True,
    )

    matches = (
        matches
        .sort_values(
            [
                "site",
                "year",
                "aop_month",
                "product_id",
                "plotID",
                "tile_easting",
                "tile_northing",
            ]
        )
        .reset_index(drop=True)
    )

    # --------------------------------------------------------------
    # Summary
    # --------------------------------------------------------------

    summary = (
        matches
        .groupby(
            [
                "site",
                "year",
                "aop_month",
                "product_id",
                "tile_id",
                "tile_easting",
                "tile_northing",
            ],
            dropna=False,
        )
        .agg(
            # Number of distinct protocol-specific TOS spatial units
            n_intersecting_spatial_units=(
                "spatial_unit_id",
                "nunique",
            ),

            # Number of distinct NEON plot IDs represented
            n_intersecting_plot_ids=(
                "plotID",
                "nunique",
            ),

            total_spatial_unit_intersection_area_m2=(
                "intersection_area_m2",
                "sum",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "site",
                "year",
                "aop_month",
                "product_id",
                "tile_easting",
                "tile_northing",
            ]
        )
    )

    # --------------------------------------------------------------
    # Save
    # --------------------------------------------------------------

    matches.to_csv(
        matches_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------------
    # QA report
    # --------------------------------------------------------------

    print("\nStep 04 complete.")

    print(
        f"Spatial-unit × product × tile matches: "
        f"{len(matches):,}"
    )

    print(
        "Unique candidate product-specific tiles:",
        summary[
            [
                "site",
                "year",
                "aop_month",
                "product_id",
                "tile_id",
            ]
        ].drop_duplicates().shape[0],
    )

    # --------------------------------------------------------------
    # Multi-tile spatial units
    # --------------------------------------------------------------

    multi_tile = (
        matches
        .groupby(
            [
                "site",
                "year",
                "aop_month",
                "product_id",
                "spatial_unit_id",
            ],
            dropna=False,
        )["tile_id"]
        .nunique()
    )

    print(
        "Spatial-unit/acquisition combinations intersecting >1 tile:",
        int((multi_tile > 1).sum()),
    )

    # --------------------------------------------------------------
    # Centroid QC
    #
    # Correct QA unit:
    # site × year × month × product × spatial_unit_id
    #
    # Each spatial unit should normally have exactly one intersecting
    # tile containing its corresponding centroid.
    # --------------------------------------------------------------

    centroid_qc = (
        matches
        .groupby(
            [
                "site",
                "year",
                "aop_month",
                "product_id",
                "spatial_unit_id",
            ],
            dropna=False,
        )
        .agg(
            n_tiles=("tile_id", "nunique"),
            n_centroid_tiles=("centroid_in_tile", "sum"),
        )
        .reset_index()
    )

    centroid_failures = (
        centroid_qc["n_centroid_tiles"] != 1
    )

    print(
        "Spatial-unit/acquisition combinations:",
        len(centroid_qc),
    )

    print(
        "Centroid QC failures:",
        int(centroid_failures.sum()),
    )

    print(
        "Additional intersecting tile rows not containing centroid:",
        int(
            (matches["centroid_in_tile"] == False).sum()
        ),
    )

    print("\nCentroid-containing tiles per spatial unit:")
    print(
        centroid_qc["n_centroid_tiles"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    # --------------------------------------------------------------
    # Polygon coverage QA
    # --------------------------------------------------------------

    coverage_qc = (
        matches
        .groupby(
            [
                "site",
                "year",
                "aop_month",
                "product_id",
                "spatial_unit_id"
            ],
            dropna=False,
        )
        .agg(
            n_tiles=("tile_id", "nunique"),
            coverage_fraction=(
                "plot_fraction_in_tile",
                "sum"
            ),
        )
        .reset_index()
    )

    coverage_qc["full_coverage"] = (
        coverage_qc["coverage_fraction"] >= 0.999
    )

    print(
        "Fully covered spatial-unit/acquisition combinations:",
        int(coverage_qc["full_coverage"].sum()),
        "/",
        len(coverage_qc),
    )

    print(
        "Minimum polygon coverage fraction:",
        round(
            coverage_qc["coverage_fraction"].min(),
            4,
        ),
    )

    print(f"\nSaved:\n  {matches_path}")
    print(f"  {summary_path}")


if __name__ == "__main__":
    main()