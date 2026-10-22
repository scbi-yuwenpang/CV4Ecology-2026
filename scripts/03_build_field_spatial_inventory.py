#!/usr/bin/env python
"""
Step 03: Build NEON TOS field spatial inventory from All_NEON_TOS_Plots_V11.

Downloads the official NEON TOS V11 spatial reference package, extracts its
Centroids, Points, Polygons, and Subplots layers, filters to SCBI, HARV, BART,
and MLBS, and writes GeoPackage layers plus a lightweight inventory CSV.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
import yaml

SITES = ["SCBI", "HARV", "BART", "MLBS"]
CONFIG_PATH = Path("configs/paths.local.yml")
TOS_V11_URL = (
    "https://data.neonscience.org/documents/10179/2233450/"
    "All_NEON_TOS_Plots_V11/473ba83e-389c-caa5-479e-9bd9e0178d4e"
    "?download=true&version=1.0"
)


def load_config(path: Path = CONFIG_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. "
            "Create configs/paths.local.yml first."
        )
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "data_root" not in cfg:
        raise ValueError(f"data_root is missing from {path}")
    return cfg


def download_zip(url: str, destination: Path, refresh: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        print(f"Using existing download: {destination}")
        return destination

    print("Downloading All_NEON_TOS_Plots_V11 (about 20 MB)...")
    r = requests.get(url, stream=True, timeout=120)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    done = 0
    with destination.open("wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\rDownloaded {done / total * 100:6.2f}%", end="", flush=True)
    if total:
        print()
    print(f"Saved: {destination}")
    return destination


def extract_zip(zip_path: Path, out_dir: Path, refresh: bool = False) -> Path:
    marker = out_dir / ".extracted"
    if marker.exists() and not refresh:
        print(f"Using existing extracted package: {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if refresh:
        for p in out_dir.iterdir():
            if p.is_dir():
                import shutil
                shutil.rmtree(p)
            else:
                p.unlink()
    print(f"Extracting: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")
    return out_dir


def spatial_candidates(root: Path) -> list[Path]:
    exts = {".shp", ".gpkg", ".geojson", ".csv", ".txt"}
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def classify(path: Path) -> str | None:
    n = path.stem.lower()
    if "centroid" in n:
        return "centroids"
    if "subplot" in n:
        return "subplots"
    if "polygon" in n:
        return "polygons"
    if "point" in n:
        return "points"
    return None


def site_column(columns: list[str]) -> str | None:
    preferred = ["siteID", "siteCode", "site", "SITEID", "SITECODE", "site_id", "site_code"]
    low = {c.lower(): c for c in columns}
    for c in preferred:
        if c.lower() in low:
            return low[c.lower()]
    for c in columns:
        if "site" in c.lower():
            return c
    return None


def read_candidate(path: Path) -> gpd.GeoDataFrame | None:
    try:
        if path.suffix.lower() in {".shp", ".gpkg", ".geojson"}:
            return gpd.read_file(path)
        df = pd.read_csv(path, sep=None, engine="python")
        easting = next((c for c in df.columns if c.lower() == "easting"), None)
        northing = next((c for c in df.columns if c.lower() == "northing"), None)
        zone = next((c for c in df.columns if c.lower() in {"utmzone", "utm_zone", "zone"}), None)
        if easting and northing and zone:
            vals = df[zone].dropna().astype(str).map(lambda x: re.search(r"(\d{1,2})", x))
            zones = [int(m.group(1)) for m in vals if m]
            if zones and len(set(zones)) == 1:
                epsg = 32600 + zones[0]
                return gpd.GeoDataFrame(
                    df, geometry=gpd.points_from_xy(df[easting], df[northing]), crs=f"EPSG:{epsg}"
                )
        lat = next((c for c in df.columns if c.lower() == "latitude"), None)
        lon = next((c for c in df.columns if c.lower() == "longitude"), None)
        if lat and lon:
            return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs="EPSG:4326")
    except Exception as exc:
        print(f"Warning: could not read {path}: {exc}")
    return None


def filter_sites(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame | None:
    col = site_column(list(gdf.columns))
    if col is None:
        return None
    mask = gdf[col].astype(str).str.upper().isin(SITES)
    out = gdf.loc[mask].copy()
    if out.empty:
        return None
    out["project_site"] = out[col].astype(str).str.upper()
    return out


def write_gpkg(gdf: gpd.GeoDataFrame, out: Path, layer: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    gdf.to_file(out, layer=layer, driver="GPKG")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-download and re-extract V11.")
    args = parser.parse_args()

    cfg = load_config()
    data_root = Path(cfg["data_root"])
    project_root = Path(cfg["project_root"])
    reference = data_root / "raw" / "field_spatial" / "All_NEON_TOS_Plots_V11"
    zip_path = reference.parent / "All_NEON_TOS_Plots_V11.zip"
    out_root = data_root / "interim" / "field_spatial"

    # zip_file = download_zip(TOS_V11_URL, zip_path, refresh=args.refresh)
    # source_root = extract_zip(zip_file, reference, refresh=args.refresh)
    # source_root = reference

    candidates = spatial_candidates(reference)
    print(f"Found {len(candidates)} candidate spatial/text files.")

    inventory_parts = []
    used_layers = set()

    for path in candidates:
        layer_type = classify(path)
        if layer_type is None:
            continue
        gdf = read_candidate(path)
        if gdf is None or gdf.empty:
            continue
        filtered = filter_sites(gdf)
        if filtered is None:
            continue

        # Prefer a single source file for each layer type. If duplicates exist,
        # keep all matching records by concatenating them below.
        print(f"{layer_type}: {len(filtered):,} target-site records from {path.name}")
        filtered["source_file"] = str(path)
        filtered["source_layer"] = layer_type
        inventory_parts.append(filtered)
        used_layers.add(layer_type)

    if not inventory_parts:
        raise RuntimeError(
            "No target-site TOS spatial records were found in the V11 package. "
            "Inspect the extracted package and field names."
        )

    # Save each representation separately.
    for layer_type in sorted(used_layers):
        pieces = [x for x in inventory_parts if x["source_layer"].iloc[0] == layer_type]
        merged = pd.concat(pieces, ignore_index=True)
        merged = gpd.GeoDataFrame(merged, geometry="geometry", crs=pieces[0].crs)
        write_gpkg(merged, out_root / f"tos_{layer_type}.gpkg", layer_type)

    # Master lightweight inventory: concatenate non-geometry attributes.
    tables = []
    for gdf in inventory_parts:
        cols = [c for c in gdf.columns if c != "geometry"]
        t = gdf[cols].copy()
        tables.append(t)
    inventory = pd.concat(tables, ignore_index=True)

    table_out = project_root / "results" / "tables" / "tos_spatial_inventory.csv"
    table_out.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(table_out, index=False)

    print("\nStep 03 completed.")
    print(f"Target sites: {', '.join(SITES)}")
    print(f"Raw reference package: {reference}")
    print(f"Spatial outputs: {out_root}")
    print(f"Inventory table: {table_out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)
