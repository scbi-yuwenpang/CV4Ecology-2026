#!/usr/bin/env python
"""Step 07A: audit NEON TOS response protocols against the canonical spatial inventory.

Purpose
-------
Before calculating biodiversity or vegetation-response metrics, determine which
field sampling events actually occur at which NEON plot/grid IDs and how those
IDs map to the authoritative TOS V11 polygon inventory used in Steps 03-06.

Protocols audited
-----------------
Plants                DP1.10058.001  div_1m2Data + div_10m2Data100m2Data
Ground beetles        DP1.10022.001  bet_fielddata
Breeding landbirds    DP1.10003.001  brd_perpoint
Small mammals         DP1.10072.001  mam_perplotnight
Vegetation structure  DP1.10098.001  vst_perplotperyear

The script intentionally does NOT calculate diversity. It creates an empirical
protocol x site x year x plot/grid inventory and diagnoses the mapping to TOS
plotType/subtype/subSpec/plotSize/plotDim.

Default analytical years are taken from:
    results/tables/neon_aop_candidate_months.csv

Default spatial inventory:
    data/interim/field_spatial/tos_polygons.gpkg

Outputs
-------
results/tables/07a_tos_protocol_events.csv
results/tables/07a_tos_protocol_spatial_match.csv
results/tables/07a_tos_protocol_year_summary.csv
results/tables/07a_tos_protocol_spatial_crosswalk.csv
results/tables/07a_neon_source_files.csv
results/tables/07a_inventory_protocol_candidates.csv
results/tables/07a_run_manifest.json

Only the small protocol tables listed above are downloaded. Source CSVs are
cached under data/raw/tos/07a_audit/ so reruns do not redownload unchanged files.

Authentication
--------------
Set NEON_TOKEN in the shell before running. Never put the token in this script.
# bool(os.environ.get('NEON_TOKEN')) = True
Example
-------
python scripts/07a_audit_tos_response_support.py

To freeze the audit to a release instead of using current release + provisional:
python scripts/07a_audit_tos_response_support.py --release RELEASE-2026 --exclude-provisional

To audit all available years instead of only AOP candidate years:
python scripts/07a_audit_tos_response_support.py --all-years
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable

import pandas as pd
import requests

VERSION = "0.1.0"
LOGGER = logging.getLogger("step07a")
API_BASE = "https://data.neonscience.org/api/v0"

SITES_DEFAULT = ["BART", "HARV", "MLBS", "SCBI"]

IDENTITY = [
    "project_site", "plotID", "pointID", "plotType",
    "subtype", "subSpec", "plotSize", "plotDim",
]

PROTOCOLS = {
    "plants": {
        "product_id": "DP1.10058.001",
        "tables": ["div_1m2Data", "div_10m2Data100m2Data"],
        "expected_role": "base_plot",
    },
    "ground_beetles": {
        "product_id": "DP1.10022.001",
        "tables": ["bet_fielddata"],
        "expected_role": "base_plot",
    },
    "breeding_birds": {
        "product_id": "DP1.10003.001",
        "tables": ["brd_perpoint"],
        "expected_role": "bird_grid",
    },
    "small_mammals": {
        "product_id": "DP1.10072.001",
        "tables": ["mam_perplotnight"],
        "expected_role": "mammal_grid",
    },
    "vegetation_structure": {
        "product_id": "DP1.10098.001",
        "tables": ["vst_perplotperyear"],
        "expected_role": "base_plot",
    },
}

# We read only columns useful for spatial/event auditing. Missing columns are
# allowed because NEON schemas can evolve.
COMMON_WANTED = {
    "siteID", "plotID", "pointID", "eventID",
    "startDate", "endDate", "collectDate", "eventDate",
    "startDateTime", "endDateTime",
    "subplotID", "trapID", "trapCoordinate",
    "nightuid", "nightUID", "sampleID",
    "mammalGridSampleType", "mammalGridSamplingType",
    "samplingImpractical", "gridCompletion",
    "remarks", "protocolVersion",
}

DATE_COLUMNS = [
    "collectDate", "startDate", "eventDate", "endDate",
    "startDateTime", "endDateTime",
]


def canonical(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return format(float(value), ".15g")
    return str(value).strip()


def atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temp.replace(path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def resolve_rooted(path: Path, project_root: Path) -> Path:
    return path if path.is_absolute() else project_root / path


def read_candidate_site_years(path: Path, sites: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)

    if "site" in frame:
        site_col = "site"
    elif "project_site" in frame:
        site_col = "project_site"
    elif "siteID" in frame:
        site_col = "siteID"
    else:
        raise ValueError("Candidate table needs site, project_site, or siteID.")

    out = pd.DataFrame({"site": frame[site_col].astype(str).str.strip().str.upper()})

    if "year" in frame:
        out["year"] = pd.to_numeric(frame["year"], errors="coerce")
    else:
        month_col = next((c for c in ("aop_month", "month") if c in frame), None)
        if month_col is None:
            raise ValueError("Candidate table needs year or aop_month/month.")
        parsed = pd.to_datetime(frame[month_col], errors="coerce")
        out["year"] = parsed.dt.year

    out = out[out.site.isin(sites) & out.year.notna()].copy()
    out["year"] = out.year.astype(int)
    return out.drop_duplicates().sort_values(["site", "year"]).reset_index(drop=True)


def read_inventory(path: Path, sites: list[str], layer: str | None) -> pd.DataFrame:
    import geopandas as gpd

    kwargs = {"layer": layer} if layer else {}
    units = gpd.read_file(path, **kwargs)

    if "project_site" not in units:
        site_col = next((c for c in ("site", "siteID") if c in units), None)
        if site_col is None:
            raise ValueError("Spatial inventory has no project_site/site/siteID.")
        units["project_site"] = units[site_col]

    units["project_site"] = units["project_site"].astype(str).str.strip().str.upper()
    units = units[units.project_site.isin(sites)].copy()

    missing = [c for c in IDENTITY if c not in units]
    if missing:
        raise ValueError(f"TOS identity fields missing from inventory: {missing}")

    for col in IDENTITY:
        units[col] = units[col].map(canonical)

    # Use upstream spatial_unit_id if available. Otherwise create an explicitly
    # local inventory identity hash; do not pretend it is a Step-04/06 ID.
    if "spatial_unit_id" in units:
        units["spatial_unit_id"] = units["spatial_unit_id"].map(canonical)
    else:
        def identity_hash(row: pd.Series) -> str:
            geometry_token = row.geometry.wkb_hex if row.geometry is not None else ""
            payload = "|".join([*(row[c] for c in IDENTITY), geometry_token])
            return "tos07inv_" + hashlib.sha256(payload.encode()).hexdigest()[:20]
        units["spatial_unit_id"] = units.apply(identity_hash, axis=1)

    if units["spatial_unit_id"].eq("").any() or units["spatial_unit_id"].duplicated().any():
        raise ValueError("Inventory spatial_unit_id values must be nonempty and unique.")

    units["geometry_role_hint"] = units.apply(classify_geometry_role, axis=1)
    return pd.DataFrame(units.drop(columns="geometry"))


def classify_geometry_role(row: pd.Series) -> str:
    text = " ".join(
        canonical(row.get(c, "")).lower()
        for c in ("plotType", "subtype", "subSpec", "plotSize", "plotDim")
    )
    compact = re.sub(r"[^a-z0-9]+", "", text)

    if "birdgrid" in compact or "ninepoints" in compact:
        return "bird_grid"
    if "mammalgrid" in compact or "smallmammal" in compact:
        return "mammal_grid"
    if "tickplot" in compact:
        return "tick_plot"
    if "baseplot" in compact:
        return "base_plot"
    # Some V11 layers may encode the support mainly by dimensions.
    if "500x500" in text or "500 x 500" in text:
        return "bird_grid_context"
    if "90x90" in text or "90 x 90" in text:
        return "mammal_grid_context"
    return "other_or_unspecified"


def request_json(
    session: requests.Session,
    method: str,
    url: str,
    token: str,
    *,
    retries: int = 4,
    **kwargs: Any,
) -> dict:
    headers = dict(kwargs.pop("headers", {}))
    headers["X-API-Token"] = token

    for attempt in range(retries + 1):
        response = session.request(method, url, headers=headers, timeout=120, **kwargs)
        if response.status_code == 429 and attempt < retries:
            delay = max(float(response.headers.get("Retry-After", "1")), 1.0)
            LOGGER.warning("NEON API rate limit; retrying in %.1f s", delay)
            time.sleep(delay)
            continue
        if response.status_code >= 500 and attempt < retries:
            delay = min(2 ** attempt, 10)
            LOGGER.warning("NEON API %s; retrying in %s s", response.status_code, delay)
            time.sleep(delay)
            continue
        response.raise_for_status()
        return response.json()

    raise RuntimeError("Unreachable")


def query_product_files(
    session: requests.Session,
    token: str,
    product_id: str,
    sites: list[str],
    start_month: str,
    end_month: str,
    include_provisional: bool,
    release: str,
) -> list[dict]:
    payload: dict[str, Any] = {
        "productCode": product_id,
        "siteCodes": sites,
        "startDateMonth": start_month,
        "endDateMonth": end_month,
        "package": "basic",
        "includeProvisional": include_provisional,
    }
    if release.lower() != "current":
        payload["release"] = release

    result = request_json(
        session,
        "POST",
        f"{API_BASE}/data/query",
        token,
        json=payload,
    )

    data = result.get("data", {})
    rows: list[dict] = []
    for rel in data.get("releases", []) or []:
        release_name = canonical(rel.get("release")) or "UNKNOWN"
        generation = canonical(rel.get("generationDate"))
        for package in rel.get("packages", []) or []:
            site = canonical(package.get("siteCode")).upper()
            month = canonical(package.get("month"))
            for f in package.get("files", []) or []:
                rows.append({
                    "product_id": product_id,
                    "release": release_name,
                    "release_generation": generation,
                    "site": site,
                    "month": month,
                    "package_generation": canonical(package.get("generationDate")),
                    "package_type": canonical(package.get("packageType")),
                    "file_name": canonical(f.get("name")),
                    "file_size": f.get("size"),
                    "md5": canonical(f.get("md5")),
                    "crc32c": canonical(f.get("crc32c")),
                    "url": canonical(f.get("url")),
                })
    return rows


def infer_table_name(file_name: str, allowed_tables: Iterable[str]) -> str:
    lower = file_name.lower()
    for table in allowed_tables:
        if table.lower() in lower:
            return table
    return ""


def release_rank(label: str) -> int:
    text = canonical(label).upper()
    if "PROVISIONAL" in text:
        return 10_000
    match = re.search(r"RELEASE-(\d{4})", text)
    return int(match.group(1)) if match else 0


def choose_source_files(
    all_files: pd.DataFrame,
    site_years: pd.DataFrame | None,
) -> pd.DataFrame:
    if all_files.empty:
        return all_files

    frame = all_files.copy()
    frame["year"] = pd.to_numeric(frame["month"].str[:4], errors="coerce")
    frame = frame[frame.year.notna()].copy()
    frame["year"] = frame.year.astype(int)

    if site_years is not None:
        frame = frame.merge(site_years.assign(_wanted=True), on=["site", "year"], how="inner")

    frame = frame[frame["source_table"].ne("") & frame["url"].ne("")].copy()
    if frame.empty:
        return frame

    frame["_release_rank"] = frame["release"].map(release_rank)
    frame["_generation"] = pd.to_datetime(
        frame["package_generation"].where(frame["package_generation"].ne(""), frame["release_generation"]),
        errors="coerce",
        utc=True,
    )

    # A current-data query may expose overlapping release/provisional packages.
    # Keep the newest/highest-precedence file for each site-month-table.
    frame = frame.sort_values(
        ["product_id", "site", "month", "source_table", "_release_rank", "_generation"],
        ascending=[True, True, True, True, False, False],
        na_position="last",
    )
    frame = frame.drop_duplicates(
        ["product_id", "site", "month", "source_table"],
        keep="first",
    )
    return frame.drop(columns=["_release_rank", "_generation"], errors="ignore")


def download_file(
    session: requests.Session,
    token: str,
    row: pd.Series,
    cache_root: Path,
    overwrite: bool,
) -> Path:
    dest = (
        cache_root
        / row["product_id"]
        / row["site"]
        / row["month"]
        / row["file_name"]
    )
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not overwrite:
        expected_size = row.get("file_size")
        if pd.isna(expected_size) or int(expected_size) == dest.stat().st_size:
            return dest

    headers = {"X-API-Token": token}
    with session.get(row["url"], headers=headers, stream=True, timeout=180) as response:
        response.raise_for_status()
        temp = dest.with_suffix(dest.suffix + ".tmp")
        with temp.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
        temp.replace(dest)
    return dest


def first_present(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    out = pd.Series("", index=frame.index, dtype="object")
    for col in columns:
        if col not in frame:
            continue
        values = frame[col].fillna("").astype(str).str.strip()
        mask = out.eq("") & values.ne("")
        out.loc[mask] = values.loc[mask]
    return out


def load_audit_rows(path: Path, meta: pd.Series, assemblage: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0)
    present = [c for c in header.columns if c in COMMON_WANTED]
    if not present:
        raise ValueError(f"No audit columns found in {path.name}. Columns: {list(header.columns)[:20]}")

    frame = pd.read_csv(path, usecols=present, dtype=str, low_memory=False)
    for col in frame.columns:
        frame[col] = frame[col].fillna("").astype(str).str.strip()

    frame["assemblage"] = assemblage
    frame["product_id"] = meta["product_id"]
    frame["source_table"] = meta["source_table"]
    frame["source_file"] = meta["file_name"]
    frame["release"] = meta["release"]
    frame["package_month"] = meta["month"]
    frame["site"] = (
        frame["siteID"].str.upper()
        if "siteID" in frame
        else pd.Series(meta["site"], index=frame.index)
    )
    frame["site"] = frame["site"].replace("", meta["site"]).str.upper()

    # Package month is authoritative for the monthly delivery; sample_date is
    # kept for exact temporal QC later.
    frame["year"] = int(str(meta["month"])[:4])
    frame["sample_date"] = first_present(frame, DATE_COLUMNS)

    for col in ("plotID", "pointID", "eventID", "subplotID", "trapID",
                "trapCoordinate", "nightuid", "nightUID"):
        if col not in frame:
            frame[col] = ""

    frame["night_uid"] = first_present(frame, ["nightuid", "nightUID"])

    # Protocol-aware event key. This prevents species/trap rows from being
    # mistaken for independent biodiversity response observations.
    if assemblage == "ground_beetles":
        basis = first_present(frame, ["collectDate", "sample_date"])
        frame["event_key"] = frame["plotID"] + "|" + basis
    elif assemblage == "small_mammals":
        fallback = frame["plotID"] + "|" + first_present(frame, ["collectDate", "sample_date"])
        frame["event_key"] = frame["night_uid"].where(frame["night_uid"].ne(""), fallback)
    elif assemblage == "breeding_birds":
        fallback = (
            frame["plotID"] + "|" + frame["pointID"] + "|"
            + first_present(frame, ["startDate", "sample_date"])
        )
        frame["event_key"] = frame["eventID"].where(frame["eventID"].ne(""), fallback)
    else:
        fallback = frame["plotID"] + "|" + frame["sample_date"]
        frame["event_key"] = frame["eventID"].where(frame["eventID"].ne(""), fallback)

    return frame


def summarize_events(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()

    group_cols = [
        "assemblage", "product_id", "site", "year",
        "plotID", "pointID", "event_key",
    ]

    def nunique_nonblank(series: pd.Series) -> int:
        x = series.fillna("").astype(str).str.strip()
        return int(x[x.ne("")].nunique())

    aggregations: dict[str, tuple[str, Any]] = {
        "n_raw_rows": ("source_file", "size"),
        "n_source_files": ("source_file", "nunique"),
        "n_source_tables": ("source_table", "nunique"),
        "source_tables": ("source_table", lambda x: ";".join(sorted(set(x)))),
        "source_releases": ("release", lambda x: ";".join(sorted(set(x)))),
        "sample_date": ("sample_date", lambda x: next((v for v in x if canonical(v)), "")),
        "n_subplots": ("subplotID", nunique_nonblank),
        "n_traps": ("trapID", nunique_nonblank),
        "n_trap_coordinates": ("trapCoordinate", nunique_nonblank),
    }

    optional = {
        "mammal_grid_sample_type": ["mammalGridSampleType", "mammalGridSamplingType"],
        "sampling_impractical": ["samplingImpractical"],
        "grid_completion": ["gridCompletion"],
    }
    work = raw.copy()
    for outcol, alternatives in optional.items():
        work[outcol] = first_present(work, alternatives)
        aggregations[outcol] = (
            outcol,
            lambda x: ";".join(sorted({canonical(v) for v in x if canonical(v)})),
        )

    events = (
        work.groupby(group_cols, dropna=False)
        .agg(**aggregations)
        .reset_index()
    )
    return events.sort_values(["site", "year", "assemblage", "plotID", "pointID", "event_key"])


def match_to_inventory(events: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()

    event = events.copy()
    event["plotID_norm"] = event["plotID"].map(canonical)
    event["pointID_norm"] = event["pointID"].map(canonical)

    inv = inventory.copy()
    inv["plotID_norm"] = inv["plotID"].map(canonical)
    inv["pointID_norm"] = inv["pointID"].map(canonical)

    # First-pass exact site + plotID linkage. We do not silently force a
    # point-level match because some polygon layers encode point/grid support
    # differently; point-match status is reported explicitly.
    matched = event.merge(
        inv,
        left_on=["site", "plotID_norm"],
        right_on=["project_site", "plotID_norm"],
        how="left",
        suffixes=("", "_inventory"),
        indicator=True,
    )

    matched["inventory_matched"] = matched["_merge"].eq("both")
    matched["point_match"] = pd.NA
    both_points = matched["pointID_norm"].ne("") & matched["pointID_norm_inventory"].ne("")
    matched.loc[both_points, "point_match"] = (
        matched.loc[both_points, "pointID_norm"]
        == matched.loc[both_points, "pointID_norm_inventory"]
    )

    expected = {k: v["expected_role"] for k, v in PROTOCOLS.items()}
    matched["expected_geometry_role"] = matched["assemblage"].map(expected)
    matched["geometry_role_match"] = (
        matched["geometry_role_hint"] == matched["expected_geometry_role"]
    )
    matched.loc[~matched["inventory_matched"], "geometry_role_match"] = False

    candidate_counts = (
        matched.groupby(
            ["assemblage", "site", "year", "plotID", "pointID", "event_key"],
            dropna=False,
        )["spatial_unit_id"]
        .transform(lambda x: int(x.fillna("").astype(str).str.strip().ne("").sum()))
    )
    matched["n_inventory_candidates"] = candidate_counts

    return matched.drop(columns=["_merge"], errors="ignore")


def make_year_summary(events: pd.DataFrame, matched: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()

    base = (
        events.groupby(["site", "year", "assemblage", "product_id"], dropna=False)
        .agg(
            n_events=("event_key", "nunique"),
            n_field_plotids=("plotID", lambda x: x[x.fillna("").ne("")].nunique()),
            n_field_pointids=("pointID", lambda x: x[x.fillna("").ne("")].nunique()),
        )
        .reset_index()
    )

    if matched.empty:
        base["n_matched_plotids"] = 0
        base["n_inventory_units"] = 0
        base["n_expected_role_units"] = 0
        return base

    m = matched[matched["inventory_matched"]].copy()
    group_keys = ["site", "year", "assemblage", "product_id"]
    add = (
        m.groupby(group_keys, dropna=False)
        .agg(
            n_matched_plotids=("plotID", "nunique"),
            n_inventory_units=("spatial_unit_id", "nunique"),
        )
        .reset_index()
    )
    expected_units = (
        m[m["geometry_role_match"]]
        .groupby(group_keys, dropna=False)["spatial_unit_id"]
        .nunique()
        .rename("n_expected_role_units")
        .reset_index()
    )
    add = add.merge(expected_units, on=group_keys, how="left")
    out = base.merge(add, on=group_keys, how="left")
    for col in ("n_matched_plotids", "n_inventory_units", "n_expected_role_units"):
        out[col] = out[col].fillna(0).astype(int)
    out["plotid_match_fraction"] = (
        out["n_matched_plotids"] / out["n_field_plotids"].replace(0, pd.NA)
    )
    return out.sort_values(["site", "year", "assemblage"])


def make_spatial_crosswalk(matched: pd.DataFrame) -> pd.DataFrame:
    if matched.empty:
        return pd.DataFrame()

    m = matched[matched["inventory_matched"]].copy()
    if m.empty:
        return pd.DataFrame()

    cols = [
        "assemblage", "product_id", "expected_geometry_role",
        "geometry_role_hint", "plotType", "subtype", "subSpec", "plotSize", "plotDim",
    ]
    m["_site_year"] = m["site"].astype(str) + "|" + m["year"].astype(str)
    m["_event_uid"] = (
        m["site"].astype(str) + "|" + m["year"].astype(str) + "|"
        + m["plotID"].astype(str) + "|" + m["pointID"].astype(str) + "|"
        + m["event_key"].astype(str)
    )
    out = (
        m.groupby(cols, dropna=False)
        .agg(
            n_sites=("site", "nunique"),
            n_site_years=("_site_year", "nunique"),
            n_sampled_plotids=("plotID", "nunique"),
            n_inventory_units=("spatial_unit_id", "nunique"),
            n_events=("_event_uid", "nunique"),
        )
        .reset_index()
    )
    out["geometry_role_match"] = out["geometry_role_hint"] == out["expected_geometry_role"]
    return out.sort_values(
        ["assemblage", "geometry_role_match", "n_sampled_plotids"],
        ascending=[True, False, False],
    )


def make_inventory_candidates(inventory: pd.DataFrame) -> pd.DataFrame:
    role_to_protocols = {}
    for name, spec in PROTOCOLS.items():
        role_to_protocols.setdefault(spec["expected_role"], []).append(name)

    out = inventory.copy()
    out["candidate_protocols"] = out["geometry_role_hint"].map(
        lambda r: ";".join(role_to_protocols.get(r, []))
    )
    keep = IDENTITY + ["spatial_unit_id", "geometry_role_hint", "candidate_protocols"]
    return out[keep].sort_values(["project_site", "plotID", "pointID", "geometry_role_hint"])


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--polygons",
        type=Path,
        default=Path("data/interim/field_spatial/tos_polygons.gpkg"),
    )
    parser.add_argument("--layer", help="GeoPackage layer, if the file contains multiple layers.")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("results/tables/neon_aop_candidate_months.csv"),
    )
    parser.add_argument("--sites", nargs="+", default=SITES_DEFAULT)
    parser.add_argument(
        "--release",
        default="current",
        help="current (default) or an exact NEON release tag such as RELEASE-2026.",
    )
    parser.add_argument(
        "--exclude-provisional",
        action="store_true",
        help="With --release current, exclude provisional data.",
    )
    parser.add_argument(
        "--all-years",
        action="store_true",
        help="Audit all available field years instead of only AOP candidate years.",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2013,
        help="Used only with --all-years (default 2013).",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=None,
        help="Used only with --all-years; default is current calendar year.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/tos/07a_audit"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tables"),
    )
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate local inputs and print planned queries only.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )

    root = args.project_root.resolve()
    polygons = resolve_rooted(args.polygons, root)
    candidates_path = resolve_rooted(args.candidates, root)
    cache_root = resolve_rooted(args.cache_dir, root)
    output_dir = resolve_rooted(args.output_dir, root)
    sites = [str(s).strip().upper() for s in args.sites]

    if not polygons.exists():
        raise FileNotFoundError(polygons)

    inventory = read_inventory(polygons, sites, args.layer)
    LOGGER.info("TOS inventory rows: %d", len(inventory))
    LOGGER.info("Inventory by site:\n%s", inventory.groupby("project_site").size().to_string())

    inventory_candidates = make_inventory_candidates(inventory)
    atomic_csv(inventory_candidates, output_dir / "07a_inventory_protocol_candidates.csv")

    if args.all_years:
        from datetime import datetime
        end_year = args.end_year or datetime.now().year
        site_years = None
        start_month = f"{args.start_year:04d}-01"
        end_month = f"{end_year:04d}-12"
    else:
        if not candidates_path.exists():
            raise FileNotFoundError(candidates_path)
        site_years = read_candidate_site_years(candidates_path, sites)
        if site_years.empty:
            raise ValueError("No candidate site-years remain.")
        start_month = f"{site_years.year.min():04d}-01"
        end_month = f"{site_years.year.max():04d}-12"
        LOGGER.info("AOP candidate site-years: %d", len(site_years))

    include_provisional = not args.exclude_provisional

    plan = {
        "version": VERSION,
        "sites": sites,
        "date_range": [start_month, end_month],
        "release": args.release,
        "include_provisional": include_provisional,
        "all_years": args.all_years,
        "protocols": PROTOCOLS,
        "inventory_rows": len(inventory),
        "candidate_site_years": None if site_years is None else site_years.to_dict(orient="records"),
    }

    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    token = os.environ.get("NEON_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "NEON_TOKEN is not set. In PowerShell, activate cv4eco-2026 and run:\n"
            '  $env:NEON_TOKEN = "YOUR_TOKEN"\n'
            "Then rerun this script."
        )

    session = requests.Session()
    source_rows: list[dict] = []

    for assemblage, spec in PROTOCOLS.items():
        product_id = spec["product_id"]
        LOGGER.info("Querying %s (%s)", assemblage, product_id)
        rows = query_product_files(
            session=session,
            token=token,
            product_id=product_id,
            sites=sites,
            start_month=start_month,
            end_month=end_month,
            include_provisional=include_provisional,
            release=args.release,
        )
        for row in rows:
            row["assemblage"] = assemblage
            row["source_table"] = infer_table_name(row["file_name"], spec["tables"])
            source_rows.append(row)

    source_all = pd.DataFrame(source_rows)
    if source_all.empty:
        raise RuntimeError("NEON API returned no source files for the requested products/sites/range.")

    selected = choose_source_files(source_all, site_years)
    if selected.empty:
        raise RuntimeError(
            "No target protocol tables were found after filtering. "
            "Inspect NEON file naming/schema changes before proceeding."
        )

    atomic_csv(selected, output_dir / "07a_neon_source_files.csv")
    LOGGER.info("Selected source CSV files: %d", len(selected))

    raw_parts: list[pd.DataFrame] = []
    for _, meta in selected.iterrows():
        path = download_file(
            session,
            token,
            meta,
            cache_root,
            overwrite=args.overwrite_cache,
        )
        LOGGER.info("Reading %s %s %s %s", meta["site"], meta["month"], meta["source_table"], path.name)
        raw_parts.append(load_audit_rows(path, meta, meta["assemblage"]))

    raw = pd.concat(raw_parts, ignore_index=True, sort=False) if raw_parts else pd.DataFrame()
    events = summarize_events(raw)
    if events.empty:
        raise RuntimeError("Target source files downloaded, but no field events were reconstructed.")

    # Keep only candidate site-years after deriving event/package years.
    if site_years is not None:
        events = events.merge(site_years.assign(_candidate=True), on=["site", "year"], how="inner")
        events = events.drop(columns="_candidate")

    matched = match_to_inventory(events, inventory)
    year_summary = make_year_summary(events, matched)
    crosswalk = make_spatial_crosswalk(matched)

    atomic_csv(events, output_dir / "07a_tos_protocol_events.csv")
    atomic_csv(matched, output_dir / "07a_tos_protocol_spatial_match.csv")
    atomic_csv(year_summary, output_dir / "07a_tos_protocol_year_summary.csv")
    atomic_csv(crosswalk, output_dir / "07a_tos_protocol_spatial_crosswalk.csv")

    manifest = {
        **plan,
        "source_files_selected": len(selected),
        "events": len(events),
        "spatial_match_rows": len(matched),
        "outputs": {
            "events": str(output_dir / "07a_tos_protocol_events.csv"),
            "spatial_match": str(output_dir / "07a_tos_protocol_spatial_match.csv"),
            "year_summary": str(output_dir / "07a_tos_protocol_year_summary.csv"),
            "spatial_crosswalk": str(output_dir / "07a_tos_protocol_spatial_crosswalk.csv"),
            "source_files": str(output_dir / "07a_neon_source_files.csv"),
            "inventory_candidates": str(output_dir / "07a_inventory_protocol_candidates.csv"),
        },
    }
    atomic_json(output_dir / "07a_run_manifest.json", manifest)

    print("\n=== Step 07A: protocol/year summary ===")
    print(year_summary.to_string(index=False))

    print("\n=== Step 07A: protocol -> TOS geometry crosswalk ===")
    if crosswalk.empty:
        print("No spatial matches found.")
    else:
        display_cols = [
            "assemblage", "geometry_role_hint", "plotType", "subtype", "subSpec",
            "plotSize", "plotDim", "n_sampled_plotids", "n_inventory_units",
            "geometry_role_match",
        ]
        print(crosswalk[display_cols].to_string(index=False))

    unmatched = matched[~matched["inventory_matched"]] if not matched.empty else matched
    if not unmatched.empty:
        print("\nWARNING: field plotIDs with no inventory match:")
        cols = ["assemblage", "site", "year", "plotID", "pointID", "event_key"]
        print(unmatched[cols].drop_duplicates().head(100).to_string(index=False))

    print("\nStep 07A complete. Do not calculate diversity until this crosswalk is reviewed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
