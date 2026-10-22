#!/usr/bin/env python
"""Step 06 — polygon-level NEON AOP features from Google Earth Engine.

GEE does the raster work; only a small CSV of polygon summaries is returned.
Run from the project root, for example:

Pilot:
python scripts/06_extract_aop_features_gee.py \
    --ee-project rse-global-wetlands \
    --sites BART --years 2017 --hsi-products DP3.30006.001 \
    --limit-units 5 --output results/tables/06_bart_2017_pilot.csv

Full candidate inventory:
python scripts/06_extract_aop_features_gee.py \
    --ee-project rse-global-wetlands \
    --output results/tables/06_aop_features_gee.csv
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
from pathlib import Path
import re

import pandas as pd

LOG = logging.getLogger("step06")
ROOT = "projects/neon-prod-earthengine/assets/"
HSI_ASSETS = {
    "DP3.30006.001": ROOT + "HSI_REFL/001",
    "DP3.30006.002": ROOT + "HSI_REFL/002",
}
CHM_ASSET = ROOT + "CHM/001"

IDENTITY = [
    "project_site", "plotID", "pointID", "plotType",
    "subtype", "subSpec", "plotSize", "plotDim",
]
TARGET_NM = {"red": 665.0, "nir": 842.0, "rededge": 705.0, "swir": 1610.0}
# Both NEON GEE hyperspectral collections (.001 and .002) store reflectance
# scaled by 10,000 according to the Earth Engine catalog. Use the documented
# product definition rather than relying on a per-image SCALE_FACTOR property,
# which is missing/invalid for some publisher assets (e.g. BART 2022 .002).
HSI_SCALE_FACTOR = 10000.0

FEATURES = [
    "red_mean", "nir_mean",
    "ndvi_mean", "ndvi_sd", "ndvi_iqr",
    "ndre_mean", "ndre_sd", "ndre_iqr",
    "ndmi_mean", "ndmi_sd", "ndmi_iqr",
    "nirv_mean", "nirv_sd",
    "chm_mean", "chm_median", "chm_p90", "chm_p95",
    "chm_sd", "chm_iqr", "chm_cv",
    "chm_cover_gt10", "chm_cover_gt20", "chm_upper_relief_m",
]


def clean(x):
    if x is None or pd.isna(x):
        return ""
    return str(x).strip()


def first_existing(frame, names):
    for name in names:
        if name in frame.columns:
            return name
    raise ValueError(f"Expected one of {names}; found {list(frame.columns)}")


def read_candidates(path, args):
    x = pd.read_csv(path)
    site_col = first_existing(x, ["site", "project_site", "siteID"])
    out = pd.DataFrame({"site": x[site_col].astype(str).str.strip().str.upper()})

    if "year" in x:
        out["year"] = pd.to_numeric(x["year"], errors="raise").astype(int)
    else:
        month_col = first_existing(x, ["aop_month", "month"])
        out["year"] = pd.to_datetime(
            x[month_col].astype(str), format="%Y-%m", errors="raise"
        ).dt.year

    month_col = next((c for c in ["aop_month", "month"] if c in x), None)
    out["aop_month"] = x[month_col].fillna("").astype(str) if month_col else ""

    product_col = next((c for c in ["product_id", "hsi_product"] if c in x.columns), None)
    if product_col:
        out["hsi_product"] = x[product_col].astype(str).str.strip()
    else:
        out = out.merge(pd.DataFrame({"hsi_product": args.hsi_products}), how="cross")

    out = out[out.site.isin(args.sites) & out.hsi_product.isin(args.hsi_products)]
    if args.years:
        out = out[out.year.isin(args.years)]

    out = out.drop_duplicates().sort_values(["site", "year", "hsi_product"])
    if out.empty:
        raise ValueError("No AOP candidates remain after filtering.")
    return out.reset_index(drop=True)


def read_polygons(path, args):
    import geopandas as gpd

    g = gpd.read_file(path)
    if g.crs is None:
        raise ValueError("Polygon file has no CRS.")
    if "project_site" not in g:
        g["project_site"] = g[first_existing(g, ["site", "siteID"])]

    g["project_site"] = g.project_site.astype(str).str.strip().str.upper()
    g = g[g.project_site.isin(args.sites)].copy()
    missing = [c for c in IDENTITY if c not in g]
    if missing:
        raise ValueError(f"Missing polygon identity fields: {missing}")
    if g.empty or g.geometry.isna().any() or g.geometry.is_empty.any():
        raise ValueError("No valid polygons remain.")
    if not g.geometry.is_valid.all():
        raise ValueError("Invalid polygon geometry found.")

    g["polygon_area_m2"] = g.to_crs("EPSG:5070").geometry.area
    g = g.to_crs("EPSG:4326")

    if "spatial_unit_id" not in g:
        def make_id(row):
            s = "|".join(clean(row[c]) for c in IDENTITY) + "|" + row.geometry.wkb_hex
            return "tos06_" + hashlib.sha256(s.encode()).hexdigest()[:20]
        g["spatial_unit_id"] = g.apply(make_id, axis=1)

    g["spatial_unit_id"] = g.spatial_unit_id.map(clean)
    if g.spatial_unit_id.duplicated().any():
        raise ValueError("spatial_unit_id must be unique.")

    g = g.sort_values(["project_site", "spatial_unit_id"])
    if args.limit_units:
        g = g.groupby("project_site", group_keys=False).head(args.limit_units)
    return g


def parse_wavelength(value):
    if isinstance(value, (list, tuple)):
        return float(value[0])
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(value))
    if not match:
        raise ValueError(f"Cannot parse wavelength: {value!r}")
    return float(match.group())


def hsi_band_map(record):
    props = record["properties"]
    centers = {}
    for band in record["bands"]:
        name = band["id"]
        key = f"WL_FWHM_{name}"
        if re.fullmatch(r"B\d{3}", name) and key in props:
            centers[name] = parse_wavelength(props[key])
    if not centers:
        raise ValueError("No HSI wavelength metadata found.")

    selected, selected_nm = {}, {}
    for label, target in TARGET_NM.items():
        band = min(centers, key=lambda b: abs(centers[b] - target))
        if abs(centers[band] - target) > 6:
            raise ValueError(f"No HSI band within 6 nm of {target} nm.")
        selected[label], selected_nm[label] = band, centers[band]

    return selected, selected_nm


def load_group(ee, asset, site, year, visit=None):
    collection = (
        ee.ImageCollection(asset)
        .filter(ee.Filter.eq("NEON_SITE", site))
        .filter(ee.Filter.eq("FLIGHT_YEAR", year))
        .sort("system:index")
    )
    records = collection.getInfo().get("features", [])

    if visit is not None:
        records = [r for r in records
                   if clean(r["properties"].get("AOP_VISIT_NUMBER")) == str(visit)]
    if not records:
        return None, [], None, ""

    visits = {clean(r["properties"].get("AOP_VISIT_NUMBER")) for r in records}
    if len(visits) > 1:
        raise ValueError(f"{site} {year} has multiple AOP visits {sorted(visits)}; use --visit.")

    ids = [r["id"] for r in records]
    first = ee.Image(ids[0])
    projection = first.select(0).projection()
    scale = float(projection.nominalScale().getInfo())
    if abs(scale - 1.0) > 0.05:
        raise ValueError(f"Expected 1-m AOP data; got {scale:.3f} m.")

    image = ee.ImageCollection.fromImages([ee.Image(i) for i in ids]).mosaic()
    image = image.setDefaultProjection(projection)
    return image, records, projection.getInfo(), next(iter(visits))


def make_hsi_image(ee, source, records, args):
    """Build compact HSI features plus masks used to diagnose spatial support."""
    maps = [hsi_band_map(r) for r in records]
    if any(m != maps[0] for m in maps[1:]):
        raise ValueError("HSI mosaic components have inconsistent spectral metadata.")

    bands, nm = maps[0]
    raw = source.select(
        [bands[k] for k in ["red", "nir", "rededge", "swir"]],
        ["red", "nir", "rededge", "swir"],
    )
    footprint_mask = raw.mask().reduce(ee.Reducer.min())
    refl = raw.divide(HSI_SCALE_FACTOR)

    # Scientific mask used by Step 06: keep pixels whose selected reflectance
    # bands are numerically valid. NEON's ancillary ATCOR class layers are not
    # used as exclusion masks because the BART pilot showed they can label
    # otherwise valid forest reflectance as shadow/water.
    basic_mask = refl.gte(0).And(refl.lte(args.max_reflectance)).reduce(ee.Reducer.min())
    refl = refl.updateMask(basic_mask)

    def ratio(a, b, name):
        x, y = refl.select(a), refl.select(b)
        denom = x.add(y)
        return x.subtract(y).divide(denom).updateMask(denom.abs().gt(1e-6)).rename(name)

    ndvi = ratio("nir", "red", "ndvi")
    image = (refl.select(["red", "nir"])
             .addBands(ndvi)
             .addBands(ratio("nir", "rededge", "ndre"))
             .addBands(ratio("nir", "swir", "ndmi"))
             .addBands(ndvi.multiply(refl.select("nir")).rename("nirv")))
    image = image.updateMask(image.mask().reduce(ee.Reducer.min()))

    LOG.info("HSI wavelengths: red=%.1f nir=%.1f rededge=%.1f swir=%.1f nm; scale factor=%g",
             nm["red"], nm["nir"], nm["rededge"], nm["swir"], HSI_SCALE_FACTOR)
    return image, footprint_mask, basic_mask


def make_chm_image(source):
    raw = source.select("CHM").rename("chm")
    footprint_mask = raw.mask()
    chm = raw.updateMask(raw.gte(0).And(raw.lte(100)))
    image = (chm.addBands(chm.gt(10).rename("cover_gt10"))
                .addBands(chm.gt(20).rename("cover_gt20")))
    return image, footprint_mask


def ee_polygons(ee, units):
    from shapely.geometry import mapping
    return ee.FeatureCollection([
        ee.Feature(
            ee.Geometry(mapping(row.geometry), proj="EPSG:4326", geodesic=False),
            {"spatial_unit_id": row.spatial_unit_id},
        )
        for _, row in units.iterrows()
    ])


def fetch_reduce(ee, image, reducer, grid, units, args):
    result = image.reduceRegions(
        collection=ee_polygons(ee, units), reducer=reducer,
        crs=grid["crs"], crsTransform=grid["transform"],
        tileScale=args.tile_scale, maxPixelsPerRegion=args.max_pixels,
    )
    result = result.map(lambda f: ee.Feature(None, f.toDictionary())).getInfo()
    return {f["properties"]["spatial_unit_id"]: f["properties"]
            for f in result["features"]}


def reduce_once(ee, image, grid, units, args, family):
    if family == "hsi":
        reducer = (ee.Reducer.mean()
                   .combine(ee.Reducer.stdDev(), sharedInputs=True)
                   .combine(ee.Reducer.percentile([25, 75]), sharedInputs=True))
    else:
        reducer = (ee.Reducer.mean()
                   .combine(ee.Reducer.stdDev(), sharedInputs=True)
                   .combine(ee.Reducer.percentile([25, 50, 75, 90, 95], maxRaw=100000),
                            sharedInputs=True))
    return fetch_reduce(ee, image, reducer, grid, units, args)


def _single_reducer_value(props, preferred):
    """Read a one-band reducer result without depending on EE's output-key convention."""
    for key in (preferred, f"{preferred}_mean", "mean"):
        if key in props and props[key] is not None:
            return num(props[key])
    values = [num(v) for k, v in props.items()
              if k != "spatial_unit_id" and isinstance(v, (int, float))]
    values = [v for v in values if v is not None]
    return values[0] if len(values) == 1 else None


def reduce_fraction(ee, mask, name, grid, units, args):
    """Fraction of each polygon covered by a 0/1 mask at the native grid."""
    cover = mask.gt(0).unmask(0, sameFootprint=False).rename(name).toFloat()
    raw = fetch_reduce(ee, cover, ee.Reducer.mean(), grid, units, args)
    return {uid: _single_reducer_value(props, name) for uid, props in raw.items()}


def reduce_family(ee, image, grid, units, args, family):
    """Batch first; on failure, retry individual polygons."""
    try:
        return reduce_once(ee, image, grid, units, args, family)
    except Exception as exc:
        if len(units) == 1:
            return {units.iloc[0].spatial_unit_id: {"error": str(exc)}}
        LOG.warning("%s chunk failed; retrying polygons individually: %s", family.upper(), exc)
        out = {}
        for i in range(len(units)):
            one = units.iloc[[i]]
            uid = one.iloc[0].spatial_unit_id
            try:
                out.update(reduce_once(ee, image, grid, one, args, family))
            except Exception as one_exc:
                out[uid] = {"error": str(one_exc)}
        return out


def num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def delta(stats, high, low):
    a, b = num(stats.get(high)), num(stats.get(low))
    return a - b if a is not None and b is not None else None


def hsi_summary(s):
    out = {
        "red_mean": num(s.get("red_mean")),
        "nir_mean": num(s.get("nir_mean")),
        "nirv_mean": num(s.get("nirv_mean")),
        "nirv_sd": num(s.get("nirv_stdDev")),
    }
    for name in ["ndvi", "ndre", "ndmi"]:
        out[f"{name}_mean"] = num(s.get(f"{name}_mean"))
        out[f"{name}_sd"] = num(s.get(f"{name}_stdDev"))
        out[f"{name}_iqr"] = delta(s, f"{name}_p75", f"{name}_p25")
    return out


def chm_summary(s):
    mean, sd = num(s.get("chm_mean")), num(s.get("chm_stdDev"))
    return {
        "chm_mean": mean,
        "chm_median": num(s.get("chm_p50")),
        "chm_p90": num(s.get("chm_p90")),
        "chm_p95": num(s.get("chm_p95")),
        "chm_sd": sd,
        "chm_iqr": delta(s, "chm_p75", "chm_p25"),
        "chm_cv": sd / mean if mean and sd is not None else None,
        "chm_cover_gt10": num(s.get("cover_gt10_mean")),
        "chm_cover_gt20": num(s.get("cover_gt20_mean")),
        "chm_upper_relief_m": delta(s, "chm_p95", "chm_p50"),
    }


def new_row(candidate, unit):
    row = {
        **candidate, **{c: clean(unit[c]) for c in IDENTITY},
        "spatial_unit_id": unit.spatial_unit_id,
        "polygon_area_m2": float(unit.polygon_area_m2),
        "hsi_status": "missing_in_gee", "chm_status": "missing_in_gee",
        "hsi_footprint_fraction": None,
        "hsi_basic_valid_fraction": None,
        "hsi_valid_area_m2": None, "hsi_valid_fraction": None,
        "chm_footprint_fraction": None,
        "chm_valid_area_m2": None, "chm_valid_fraction": None,
        "usable_hsi": False, "usable_chm": False, "usable_pair": False,
        "hsi_visit": "", "chm_visit": "",
        "hsi_image_ids": "", "chm_image_ids": "",
        "hsi_error": "", "chm_error": "",
    }
    row.update({c: None for c in FEATURES})
    return row


def add_result(row, stats, family, args):
    if "error" in stats:
        row[f"{family}_status"] = "error"
        row[f"{family}_error"] = stats["error"]
        return

    fraction = row.get(f"{family}_valid_fraction")
    fraction = 0.0 if fraction is None else min(1.0, max(0.0, float(fraction)))
    valid_area = fraction * row["polygon_area_m2"]
    row[f"{family}_valid_area_m2"] = valid_area
    row[f"{family}_valid_fraction"] = fraction
    row.update(hsi_summary(stats) if family == "hsi" else chm_summary(stats))

    usable = fraction >= args.min_valid_fraction
    row[f"usable_{family}"] = usable
    row[f"{family}_status"] = "ok" if usable else "low_valid_coverage"


def process_candidate(ee, candidate, units, args):
    site, year, product = candidate["site"], int(candidate["year"]), candidate["hsi_product"]
    site_units = units[units.project_site.eq(site)]
    LOG.info("%s %s %s: %d polygons", site, year, product, len(site_units))

    hsi, hsi_records, hsi_grid, hsi_visit = load_group(
        ee, HSI_ASSETS[product], site, year, args.visit
    )
    hsi_features = hsi_footprint = hsi_basic_mask = None
    if hsi is not None:
        hsi_features, hsi_footprint, hsi_basic_mask = make_hsi_image(ee, hsi, hsi_records, args)

    chm_visit_request = int(hsi_visit) if hsi_visit else args.visit
    chm, chm_records, chm_grid, chm_visit = load_group(
        ee, CHM_ASSET, site, year, chm_visit_request
    )
    chm_features = chm_footprint = None
    if chm is not None:
        chm_features, chm_footprint = make_chm_image(chm)

    hsi_ids = "|".join(r["id"] for r in hsi_records)
    chm_ids = "|".join(r["id"] for r in chm_records)
    rows = []

    for start in range(0, len(site_units), args.chunk_size):
        chunk = site_units.iloc[start:start + args.chunk_size]
        hs = reduce_family(ee, hsi_features, hsi_grid, chunk, args, "hsi") if hsi_features is not None else {}
        cs = reduce_family(ee, chm_features, chm_grid, chunk, args, "chm") if chm_features is not None else {}

        hsi_fp = reduce_fraction(ee, hsi_footprint, "hsi_footprint", hsi_grid, chunk, args) if hsi_features is not None else {}
        hsi_basic = reduce_fraction(ee, hsi_basic_mask, "hsi_basic", hsi_grid, chunk, args) if hsi_features is not None else {}
        hsi_valid_mask = hsi_features.mask().reduce(ee.Reducer.min()) if hsi_features is not None else None
        hsi_valid = reduce_fraction(ee, hsi_valid_mask, "hsi_valid", hsi_grid, chunk, args) if hsi_features is not None else {}

        chm_fp = reduce_fraction(ee, chm_footprint, "chm_footprint", chm_grid, chunk, args) if chm_features is not None else {}
        chm_valid_mask = chm_features.mask().reduce(ee.Reducer.min()) if chm_features is not None else None
        chm_valid = reduce_fraction(ee, chm_valid_mask, "chm_valid", chm_grid, chunk, args) if chm_features is not None else {}

        for _, unit in chunk.iterrows():
            row = new_row(candidate, unit)
            uid = row["spatial_unit_id"]
            row.update(
                hsi_visit=clean(hsi_visit), chm_visit=clean(chm_visit),
                hsi_image_ids=hsi_ids, chm_image_ids=chm_ids,
            )
            if hsi_features is not None:
                row["hsi_footprint_fraction"] = hsi_fp.get(uid)
                row["hsi_basic_valid_fraction"] = hsi_basic.get(uid)
                row["hsi_valid_fraction"] = hsi_valid.get(uid)
                add_result(row, hs[uid], "hsi", args)
            if chm_features is not None:
                row["chm_footprint_fraction"] = chm_fp.get(uid)
                row["chm_valid_fraction"] = chm_valid.get(uid)
                add_result(row, cs[uid], "chm", args)
            row["usable_pair"] = row["usable_hsi"] and row["usable_chm"]
            rows.append(row)
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ee-project", default=os.environ.get("EE_PROJECT"))
    p.add_argument("--polygons", type=Path,
                   default=Path("data/interim/field_spatial/tos_polygons.gpkg"))
    p.add_argument("--candidates", type=Path,
                   default=Path("results/tables/neon_aop_candidate_months.csv"))
    p.add_argument("--output", type=Path,
                   default=Path("results/tables/aop_features_gee.csv"))
    p.add_argument("--sites", nargs="+", default=["BART", "HARV", "MLBS", "SCBI"])
    p.add_argument("--years", nargs="+", type=int)
    p.add_argument("--hsi-products", nargs="+", choices=list(HSI_ASSETS), default=list(HSI_ASSETS))
    p.add_argument("--visit", type=int)
    p.add_argument("--limit-units", type=int)
    p.add_argument("--chunk-size", type=int, default=10)
    p.add_argument("--max-reflectance", type=float, default=1.2)
    p.add_argument("--min-valid-fraction", type=float, default=0.95)
    p.add_argument("--tile-scale", type=float, default=4)
    p.add_argument("--max-pixels", type=int, default=10_000_000)
    args = p.parse_args(argv)
    args.sites = [s.upper() for s in args.sites]
    if args.limit_units is not None and args.limit_units < 1:
        p.error("--limit-units must be >= 1")
    if args.chunk_size < 1 or args.max_pixels < 1:
        p.error("--chunk-size and --max-pixels must be >= 1")
    if not 0 <= args.min_valid_fraction <= 1:
        p.error("--min-valid-fraction must be between 0 and 1")
    if not 0.1 <= args.tile_scale <= 16:
        p.error("--tile-scale must be between 0.1 and 16")
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.ee_project:
        raise ValueError("Supply --ee-project or set EE_PROJECT.")
    if not args.polygons.exists() or not args.candidates.exists():
        raise FileNotFoundError("Run from project root or supply --polygons/--candidates.")

    candidates = read_candidates(args.candidates, args)
    units = read_polygons(args.polygons, args)
    LOG.info("Units by site: %s", units.groupby("project_site").size().to_dict())
    LOG.info("maxPixelsPerRegion=%s; tileScale=%s", f"{args.max_pixels:,}", args.tile_scale)

    import ee
    ee.Initialize(project=args.ee_project)

    rows = []
    for candidate in candidates.to_dict("records"):
        try:
            rows.extend(process_candidate(ee, candidate, units, args))
        except Exception as exc:
            LOG.exception("Failed %s %s %s", candidate["site"], candidate["year"], candidate["hsi_product"])
            for _, unit in units[units.project_site.eq(candidate["site"])].iterrows():
                row = new_row(candidate, unit)
                row.update(hsi_status="error", chm_status="error",
                           hsi_error=str(exc), chm_error=str(exc))
                rows.append(row)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False)

    out = pd.DataFrame(rows)
    LOG.info("Saved %d rows -> %s", len(out), args.output)
    LOG.info("Usable pairs: %d", int(out.usable_pair.sum()))
    return 1 if out.hsi_status.eq("error").any() or out.chm_status.eq("error").any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
