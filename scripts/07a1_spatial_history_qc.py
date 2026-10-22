#!/usr/bin/env python
"""Step 07A.1: spatial-history QC for NEON TOS response units.

Why this step exists
--------------------
Step 07A showed that the historical TOS sampling network is not always identical
to the current All_NEON_TOS_Plots_V11 inventory. Examples include changing bird
grid counts, mammal grids, and retired/replaced plots.

This script answers four questions before response construction (07B):

1. Which historical field plotID/grid IDs are represented by a CURRENT V11
   protocol-appropriate spatial unit?
2. Which field IDs appear only under another V11 geometry, are ambiguous, or
   appear to be historical/retired?
3. How many field unit-years would be directly linkable to the native Step-06
   AOP polygon features?
4. Which units require historical-geometry recovery or protocol-specific
   geometry before AOP linkage?

Inputs produced by Step 07A
---------------------------
results/tables/07a_tos_protocol_events.csv
results/tables/07a_inventory_protocol_candidates.csv

Optional Step-06 input
----------------------
results/tables/06_aop_features_gee_final.csv

If the default AOP file is absent, spatial-history QC still runs. Point
--aop-features to the actual final Step-06 feature CSV to audit AOP linkage.

Protocol support rules
----------------------
plants:
    distributed/basePlot + tower/basePlot
ground_beetles:
    distributed/basePlot
breeding_birds:
    BART/HARV/MLBS -> birdGrid/ninePoints (direct grid-level native support)
    SCBI -> distributed/basePlot is retained ONLY as a parent/reference plot;
            it is NOT treated as the bird response footprint. Later AOP bird
            predictors should use actual point-count coordinates/buffers.
small_mammals:
    mammalGrid (both diversity and pathogen)
vegetation_structure:
    distributed/basePlot + tower/basePlot

Important
---------
A current V11 polygon is not evidence that it existed unchanged in every
historical year. This QC identifies current-vs-historical identity compatibility;
it does not reconstruct historical geometries.

Outputs
-------
results/tables/07a1_field_unit_year_status.csv
results/tables/07a1_field_unit_history.csv
results/tables/07a1_site_year_qc.csv
results/tables/07a1_taxon_site_summary.csv
results/tables/07a1_historical_or_unresolved_units.csv
results/tables/07a1_current_support_crosswalk.csv
results/tables/07a1_run_manifest.json

Example
-------
python scripts/07a1_spatial_history_qc.py

With a non-default Step-06 file:
python scripts/07a1_spatial_history_qc.py \
    --aop-features results/tables/YOUR_FINAL_STEP06.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any

import pandas as pd

VERSION = "0.1.0"
LOGGER = logging.getLogger("step07a1")

ASSEMBLAGES = [
    "plants",
    "ground_beetles",
    "breeding_birds",
    "small_mammals",
    "vegetation_structure",
]

IDENTITY = [
    "project_site", "plotID", "pointID", "plotType",
    "subtype", "subSpec", "plotSize", "plotDim",
]

SUPPORT_STATUS_ORDER = [
    "direct_native_polygon",
    "parent_plot_reference",
    "ambiguous_expected_support",
    "current_other_geometry_only",
    "historical_or_retired",
]


def canonical(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (float, int)):
        return format(float(value), ".15g")
    return str(value).strip()


def rooted(path: Path, root: Path) -> Path:
    return path if path.is_absolute() else root / path


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def atomic_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    temp.replace(path)



def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def joined_unique(series: pd.Series) -> str:
    values = sorted({canonical(v) for v in series if canonical(v)})
    return ";".join(values)


def boolish(series: pd.Series) -> pd.Series:
    """Conservative parser for CSV booleans."""
    text = series.fillna("").astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def first_nonblank(series: pd.Series) -> str:
    for value in series:
        value = canonical(value)
        if value:
            return value
    return ""


def require_columns(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [c for c in columns if c not in frame]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def read_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(path, dtype=str, low_memory=False)
    require_columns(events, ["assemblage", "site", "year", "plotID"], "07A events")

    events["assemblage"] = events["assemblage"].astype(str).str.strip()
    events["site"] = events["site"].astype(str).str.strip().str.upper()
    events["year"] = pd.to_numeric(events["year"], errors="raise").astype(int)
    events["plotID"] = events["plotID"].map(canonical)

    if events["plotID"].eq("").any():
        bad = events.loc[events["plotID"].eq(""), ["assemblage", "site", "year"]].head()
        raise ValueError(f"Blank plotID found in 07A events; inspect before QC:\n{bad}")

    for col in ("pointID", "event_key", "sample_date", "n_raw_rows"):
        if col not in events:
            events[col] = ""
        events[col] = events[col].map(canonical)

    unknown = sorted(set(events["assemblage"]) - set(ASSEMBLAGES))
    if unknown:
        LOGGER.warning("Assemblages not in 07A.1 support rules will be ignored: %s", unknown)
        events = events[events["assemblage"].isin(ASSEMBLAGES)].copy()

    return events


def read_inventory(path: Path) -> pd.DataFrame:
    inv = pd.read_csv(path, dtype=str, low_memory=False)
    require_columns(
        inv,
        ["project_site", "plotID", "pointID", "plotType", "subtype", "subSpec",
         "plotSize", "plotDim", "spatial_unit_id", "geometry_role_hint"],
        "07A inventory candidates",
    )

    for col in IDENTITY + ["spatial_unit_id", "geometry_role_hint"]:
        inv[col] = inv[col].map(canonical)
    inv["project_site"] = inv["project_site"].str.upper()

    if inv["spatial_unit_id"].eq("").any():
        raise ValueError("Blank spatial_unit_id in 07A inventory candidates.")
    if inv["spatial_unit_id"].duplicated().any():
        dup = inv.loc[inv["spatial_unit_id"].duplicated(False),
                      ["project_site", "plotID", "spatial_unit_id"]].head(20)
        raise ValueError(f"spatial_unit_id is not unique in current V11 inventory:\n{dup}")

    return inv


def support_mask(inv: pd.DataFrame, assemblage: str, site: str) -> pd.Series:
    role = inv["geometry_role_hint"]
    plot_type = inv["plotType"].str.lower()

    if assemblage == "plants":
        return role.eq("base_plot") & plot_type.isin({"distributed", "tower"})
    if assemblage == "ground_beetles":
        return role.eq("base_plot") & plot_type.eq("distributed")
    if assemblage == "small_mammals":
        return role.eq("mammal_grid")
    if assemblage == "vegetation_structure":
        return role.eq("base_plot") & plot_type.isin({"distributed", "tower"})
    if assemblage == "breeding_birds":
        if site == "SCBI":
            # Current parent/reference plot only; not the actual bird footprint.
            return role.eq("base_plot") & plot_type.eq("distributed")
        return role.eq("bird_grid")

    return pd.Series(False, index=inv.index)


def support_mode(assemblage: str, site: str) -> str:
    if assemblage == "breeding_birds" and site == "SCBI":
        return "parent_plot_reference"
    return "direct_native_polygon"


def build_current_support_crosswalk(
    events: pd.DataFrame,
    inv: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per field assemblage/site/plotID plus selected current support."""
    field_units = (
        events[["assemblage", "site", "plotID"]]
        .drop_duplicates()
        .sort_values(["assemblage", "site", "plotID"])
        .reset_index(drop=True)
    )

    all_lookup = (
        inv.groupby(["project_site", "plotID"], dropna=False)
        .agg(
            n_any_inventory_candidates=("spatial_unit_id", "nunique"),
            any_geometry_roles=("geometry_role_hint", joined_unique),
            any_spatial_unit_ids=("spatial_unit_id", joined_unique),
        )
        .reset_index()
        .rename(columns={"project_site": "site"})
    )
    field_units = field_units.merge(all_lookup, on=["site", "plotID"], how="left")
    field_units["n_any_inventory_candidates"] = (
        field_units["n_any_inventory_candidates"].fillna(0).astype(int)
    )
    for col in ("any_geometry_roles", "any_spatial_unit_ids"):
        field_units[col] = field_units[col].fillna("")

    selected_rows: list[dict[str, Any]] = []
    support_rows: list[pd.DataFrame] = []

    for row in field_units.itertuples(index=False):
        subset = inv[
            inv["project_site"].eq(row.site)
            & inv["plotID"].eq(row.plotID)
        ].copy()
        expected = subset[support_mask(subset, row.assemblage, row.site)].copy()
        n_expected = expected["spatial_unit_id"].nunique()

        mode = support_mode(row.assemblage, row.site)

        if n_expected == 1:
            chosen = expected.iloc[0]
            status = mode
            support_rows.append(
                pd.DataFrame([{
                    "assemblage": row.assemblage,
                    "site": row.site,
                    "plotID": row.plotID,
                    **{c: chosen[c] for c in IDENTITY},
                    "spatial_unit_id": chosen["spatial_unit_id"],
                    "geometry_role_hint": chosen["geometry_role_hint"],
                    "support_status": status,
                    "support_direct_for_native_aop": status == "direct_native_polygon",
                }])
            )
            chosen_id = chosen["spatial_unit_id"]
            chosen_role = chosen["geometry_role_hint"]
            chosen_desc = "|".join(
                canonical(chosen[c])
                for c in ("plotType", "subtype", "subSpec", "plotDim")
            )
        elif n_expected > 1:
            status = "ambiguous_expected_support"
            chosen_id = ""
            chosen_role = joined_unique(expected["geometry_role_hint"])
            chosen_desc = ";".join(
                sorted({
                    "|".join(canonical(r[c]) for c in ("plotType", "subtype", "subSpec", "plotDim"))
                    for _, r in expected.iterrows()
                })
            )
        elif row.n_any_inventory_candidates > 0:
            status = "current_other_geometry_only"
            chosen_id = ""
            chosen_role = ""
            chosen_desc = ""
        else:
            status = "historical_or_retired"
            chosen_id = ""
            chosen_role = ""
            chosen_desc = ""

        selected_rows.append({
            "assemblage": row.assemblage,
            "site": row.site,
            "plotID": row.plotID,
            "support_status": status,
            "n_expected_support_candidates": int(n_expected),
            "n_any_inventory_candidates": int(row.n_any_inventory_candidates),
            "any_geometry_roles": row.any_geometry_roles,
            "any_spatial_unit_ids": row.any_spatial_unit_ids,
            "current_spatial_unit_id": chosen_id,
            "current_geometry_role": chosen_role,
            "current_geometry_description": chosen_desc,
            "support_direct_for_native_aop": status == "direct_native_polygon",
            "needs_historical_geometry_recovery": status in {
                "historical_or_retired", "current_other_geometry_only",
                "ambiguous_expected_support",
            },
            "needs_protocol_specific_geometry": status == "parent_plot_reference",
        })

    unit_status = pd.DataFrame(selected_rows)

    if support_rows:
        current_support = pd.concat(support_rows, ignore_index=True)
    else:
        current_support = pd.DataFrame()

    return unit_status, current_support


def build_unit_years(events: pd.DataFrame, unit_status: pd.DataFrame) -> pd.DataFrame:
    work = events.copy()
    work["_parsed_date"] = pd.to_datetime(work["sample_date"], errors="coerce", utc=True)
    work["_raw_rows_num"] = pd.to_numeric(work["n_raw_rows"], errors="coerce").fillna(0)

    unit_year = (
        work.groupby(["assemblage", "site", "year", "plotID"], dropna=False)
        .agg(
            n_events=("event_key", "nunique"),
            n_pointids=("pointID", lambda x: len({canonical(v) for v in x if canonical(v)})),
            pointids=("pointID", joined_unique),
            sample_date_min=("_parsed_date", "min"),
            sample_date_max=("_parsed_date", "max"),
            n_underlying_raw_rows=("_raw_rows_num", "sum"),
        )
        .reset_index()
    )

    for col in ("sample_date_min", "sample_date_max"):
        unit_year[col] = unit_year[col].dt.strftime("%Y-%m-%d").fillna("")

    unit_year["n_underlying_raw_rows"] = unit_year["n_underlying_raw_rows"].astype(int)
    unit_year = unit_year.merge(
        unit_status,
        on=["assemblage", "site", "plotID"],
        how="left",
        validate="many_to_one",
    )

    return unit_year.sort_values(["assemblage", "site", "year", "plotID"])


def prepare_aop(path: Path) -> tuple[pd.DataFrame, list[str]]:
    aop = pd.read_csv(path, dtype=str, low_memory=False)

    site_col = next((c for c in ("project_site", "site", "siteID") if c in aop), None)
    if site_col is None:
        raise ValueError("AOP feature CSV needs project_site/site/siteID.")
    if "year" not in aop:
        raise ValueError("AOP feature CSV needs year.")

    aop["project_site"] = aop[site_col].astype(str).str.strip().str.upper()
    aop["year"] = pd.to_numeric(aop["year"], errors="raise").astype(int)

    missing_identity = [c for c in IDENTITY[1:] if c not in aop]
    if missing_identity:
        raise ValueError(
            "AOP feature CSV must contain the Step-06 identity fields. "
            f"Missing: {missing_identity}"
        )

    for col in IDENTITY:
        aop[col] = aop[col].map(canonical)

    # Identity + year is safer than assuming Step-06-local spatial_unit_id
    # equals Step-07-local spatial_unit_id.
    keys = IDENTITY + ["year"]

    for col in ("usable_hsi", "usable_chm", "usable_pair"):
        if col not in aop:
            aop[col] = ""
        aop[f"_{col}"] = boolish(aop[col])

    if "hsi_product" not in aop:
        aop["hsi_product"] = ""
    if "hsi_status" not in aop:
        aop["hsi_status"] = ""
    if "chm_status" not in aop:
        aop["chm_status"] = ""

    summary = (
        aop.groupby(keys, dropna=False)
        .agg(
            aop_n_rows=("year", "size"),
            aop_products=("hsi_product", joined_unique),
            aop_hsi_status=("hsi_status", joined_unique),
            aop_chm_status=("chm_status", joined_unique),
            aop_any_usable_hsi=("_usable_hsi", "any"),
            aop_any_usable_chm=("_usable_chm", "any"),
            aop_any_usable_pair=("_usable_pair", "any"),
        )
        .reset_index()
    )
    summary["aop_present"] = True
    return summary, keys


def attach_aop(
    unit_year: pd.DataFrame,
    current_support: pd.DataFrame,
    aop_summary: pd.DataFrame,
    aop_keys: list[str],
) -> pd.DataFrame:
    if current_support.empty:
        out = unit_year.copy()
        out["aop_checked"] = True
        out["aop_present"] = False
        return out

    # Attach current support identity to the field unit-year.
    support_cols = ["assemblage", "site"] + IDENTITY + [
        "spatial_unit_id", "geometry_role_hint"
    ]
    support = current_support[support_cols].copy()

    # project_site is equivalent to site but keep it because it is part of the
    # exact Step-06 identity key.
    linked = unit_year.merge(
        support,
        on=["assemblage", "site", "plotID"],
        how="left",
        suffixes=("", "_support"),
        validate="many_to_one",
    )

    # If support exists, exact inventory identity + year links to Step 06.
    linked = linked.merge(
        aop_summary,
        on=aop_keys,
        how="left",
        validate="many_to_one",
    )

    linked["aop_checked"] = True
    linked["aop_present"] = linked["aop_present"].astype("boolean").fillna(False).astype(bool)
    for col in ("aop_any_usable_hsi", "aop_any_usable_chm", "aop_any_usable_pair"):
        linked[col] = linked[col].astype("boolean").fillna(False).astype(bool)
    linked["aop_n_rows"] = pd.to_numeric(linked["aop_n_rows"], errors="coerce").fillna(0).astype(int)
    for col in ("aop_products", "aop_hsi_status", "aop_chm_status"):
        linked[col] = linked[col].fillna("")

    linked["direct_aop_present"] = (
        linked["support_direct_for_native_aop"].fillna(False).astype(bool)
        & linked["aop_present"]
    )
    linked["direct_aop_hsi_ready"] = (
        linked["support_direct_for_native_aop"].fillna(False).astype(bool)
        & linked["aop_any_usable_hsi"]
    )
    linked["direct_aop_chm_ready"] = (
        linked["support_direct_for_native_aop"].fillna(False).astype(bool)
        & linked["aop_any_usable_chm"]
    )
    linked["direct_aop_pair_ready"] = (
        linked["support_direct_for_native_aop"].fillna(False).astype(bool)
        & linked["aop_any_usable_pair"]
    )

    return linked


def attach_no_aop(unit_year: pd.DataFrame) -> pd.DataFrame:
    out = unit_year.copy()
    out["aop_checked"] = False
    out["aop_present"] = pd.NA
    out["aop_n_rows"] = pd.NA
    out["aop_products"] = ""
    out["aop_hsi_status"] = ""
    out["aop_chm_status"] = ""
    out["aop_any_usable_hsi"] = pd.NA
    out["aop_any_usable_chm"] = pd.NA
    out["aop_any_usable_pair"] = pd.NA
    out["direct_aop_present"] = pd.NA
    out["direct_aop_hsi_ready"] = pd.NA
    out["direct_aop_chm_ready"] = pd.NA
    out["direct_aop_pair_ready"] = pd.NA
    return out


def make_history(unit_year: pd.DataFrame) -> pd.DataFrame:
    group = ["assemblage", "site", "plotID"]

    def count_true(s: pd.Series) -> int:
        return int(pd.Series(s).fillna(False).astype(bool).sum())

    aggregations: dict[str, tuple[str, Any]] = {
        "first_year": ("year", "min"),
        "last_year": ("year", "max"),
        "n_years": ("year", "nunique"),
        "years": ("year", lambda x: ";".join(str(int(v)) for v in sorted(set(x)))),
        "max_points_in_year": ("n_pointids", "max"),
        "support_status": ("support_status", first_nonblank),
        "n_expected_support_candidates": ("n_expected_support_candidates", "max"),
        "n_any_inventory_candidates": ("n_any_inventory_candidates", "max"),
        "current_spatial_unit_id": ("current_spatial_unit_id", first_nonblank),
        "current_geometry_role": ("current_geometry_role", first_nonblank),
        "current_geometry_description": ("current_geometry_description", first_nonblank),
        "support_direct_for_native_aop": ("support_direct_for_native_aop", "max"),
        "needs_historical_geometry_recovery": ("needs_historical_geometry_recovery", "max"),
        "needs_protocol_specific_geometry": ("needs_protocol_specific_geometry", "max"),
        "n_unit_years": ("year", "size"),
    }

    if unit_year["aop_checked"].any():
        aggregations.update({
            "n_aop_present_years": ("aop_present", count_true),
            "n_aop_pair_ready_years": ("direct_aop_pair_ready", count_true),
        })

    out = unit_year.groupby(group, dropna=False).agg(**aggregations).reset_index()
    return out.sort_values(["assemblage", "site", "first_year", "plotID"])


def make_site_year_qc(unit_year: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (site, year, assemblage), g in unit_year.groupby(
        ["site", "year", "assemblage"], dropna=False
    ):
        statuses = g["support_status"].value_counts()
        n = len(g)
        record = {
            "site": site,
            "year": int(year),
            "assemblage": assemblage,
            "n_field_units": n,
            "n_direct_native_polygon": int(statuses.get("direct_native_polygon", 0)),
            "n_parent_plot_reference": int(statuses.get("parent_plot_reference", 0)),
            "n_ambiguous_expected_support": int(statuses.get("ambiguous_expected_support", 0)),
            "n_current_other_geometry_only": int(statuses.get("current_other_geometry_only", 0)),
            "n_historical_or_retired": int(statuses.get("historical_or_retired", 0)),
            "n_needing_historical_geometry_recovery": int(
                g["needs_historical_geometry_recovery"].fillna(False).astype(bool).sum()
            ),
            "n_needing_protocol_specific_geometry": int(
                g["needs_protocol_specific_geometry"].fillna(False).astype(bool).sum()
            ),
        }
        record["direct_current_fraction"] = (
            record["n_direct_native_polygon"] / n if n else None
        )

        if bool(g["aop_checked"].iloc[0]):
            direct_n = record["n_direct_native_polygon"]
            record["n_direct_aop_present"] = int(g["direct_aop_present"].fillna(False).sum())
            record["n_direct_aop_hsi_ready"] = int(g["direct_aop_hsi_ready"].fillna(False).sum())
            record["n_direct_aop_chm_ready"] = int(g["direct_aop_chm_ready"].fillna(False).sum())
            record["n_direct_aop_pair_ready"] = int(g["direct_aop_pair_ready"].fillna(False).sum())
            record["direct_aop_pair_ready_fraction"] = (
                record["n_direct_aop_pair_ready"] / direct_n if direct_n else None
            )
        rows.append(record)

    return pd.DataFrame(rows).sort_values(["site", "year", "assemblage"])


def make_taxon_site_summary(unit_year: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (site, assemblage), g in unit_year.groupby(["site", "assemblage"], dropna=False):
        unique_units = g[["plotID", "support_status"]].drop_duplicates()
        statuses = unique_units["support_status"].value_counts()
        record = {
            "site": site,
            "assemblage": assemblage,
            "n_site_years": g["year"].nunique(),
            "n_field_unit_years": len(g),
            "n_unique_field_units": g["plotID"].nunique(),
            "n_unique_direct_current_units": int(statuses.get("direct_native_polygon", 0)),
            "n_unique_parent_reference_units": int(statuses.get("parent_plot_reference", 0)),
            "n_unique_ambiguous_units": int(statuses.get("ambiguous_expected_support", 0)),
            "n_unique_other_geometry_only": int(statuses.get("current_other_geometry_only", 0)),
            "n_unique_historical_or_retired": int(statuses.get("historical_or_retired", 0)),
            "n_unit_years_direct_current": int(
                g["support_status"].eq("direct_native_polygon").sum()
            ),
            "n_unit_years_needing_historical_geometry": int(
                g["needs_historical_geometry_recovery"].fillna(False).astype(bool).sum()
            ),
            "n_unit_years_needing_protocol_geometry": int(
                g["needs_protocol_specific_geometry"].fillna(False).astype(bool).sum()
            ),
        }
        if bool(g["aop_checked"].iloc[0]):
            record["n_direct_aop_present_unit_years"] = int(
                g["direct_aop_present"].fillna(False).sum()
            )
            record["n_direct_aop_pair_ready_unit_years"] = int(
                g["direct_aop_pair_ready"].fillna(False).sum()
            )
        rows.append(record)

    return pd.DataFrame(rows).sort_values(["assemblage", "site"])


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("results/tables/07a_tos_protocol_events.csv"),
    )
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("results/tables/07a_inventory_protocol_candidates.csv"),
    )
    parser.add_argument(
        "--aop-features",
        type=Path,
        default=Path("results/tables/06_aop_features_gee_final.csv"),
        help="Step-06 feature CSV. Missing default is allowed; use --aop-features for another filename.",
    )
    parser.add_argument(
        "--no-aop",
        action="store_true",
        help="Run only current-vs-historical spatial QC and skip Step-06 linkage.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tables"),
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    root = args.project_root.resolve()
    events_path = rooted(args.events, root)
    inventory_path = rooted(args.inventory, root)
    aop_path = rooted(args.aop_features, root)
    output_dir = rooted(args.output_dir, root)

    for path in (events_path, inventory_path):
        if not path.exists():
            raise FileNotFoundError(path)

    events = read_events(events_path)
    inv = read_inventory(inventory_path)

    LOGGER.info(
        "Loaded %d event rows, %d current V11 spatial units.",
        len(events), len(inv),
    )

    unit_status, current_support = build_current_support_crosswalk(events, inv)
    unit_year = build_unit_years(events, unit_status)

    aop_checked = False
    if not args.no_aop and aop_path.exists():
        LOGGER.info("Auditing Step-06 AOP linkage with %s", aop_path)
        aop_summary, aop_keys = prepare_aop(aop_path)
        unit_year = attach_aop(unit_year, current_support, aop_summary, aop_keys)
        aop_checked = True
    else:
        if not args.no_aop:
            LOGGER.warning(
                "Default AOP file not found: %s. Spatial-history QC will continue without AOP linkage. "
                "Rerun with --aop-features PATH when the final Step-06 CSV is known.",
                aop_path,
            )
        unit_year = attach_no_aop(unit_year)

    history = make_history(unit_year)
    site_year = make_site_year_qc(unit_year)
    taxon_site = make_taxon_site_summary(unit_year)

    unresolved = history[
        history["support_status"].isin({
            "historical_or_retired",
            "current_other_geometry_only",
            "ambiguous_expected_support",
        })
    ].copy()

    # Selected current support is useful for reviewing the protocol-specific
    # subset of the 311-row V11 inventory.
    current_support_out = current_support.sort_values(
        ["assemblage", "site", "plotID"]
    ) if not current_support.empty else current_support

    outputs = {
        "unit_year": output_dir / "07a1_field_unit_year_status.csv",
        "history": output_dir / "07a1_field_unit_history.csv",
        "site_year": output_dir / "07a1_site_year_qc.csv",
        "taxon_site": output_dir / "07a1_taxon_site_summary.csv",
        "unresolved": output_dir / "07a1_historical_or_unresolved_units.csv",
        "current_support": output_dir / "07a1_current_support_crosswalk.csv",
        "manifest": output_dir / "07a1_run_manifest.json",
    }

    atomic_csv(unit_year, outputs["unit_year"])
    atomic_csv(history, outputs["history"])
    atomic_csv(site_year, outputs["site_year"])
    atomic_csv(taxon_site, outputs["taxon_site"])
    atomic_csv(unresolved, outputs["unresolved"])
    atomic_csv(current_support_out, outputs["current_support"])

    manifest = {
        "version": VERSION,
        "inputs": {
            "events": str(events_path),
            "events_sha256": file_sha256(events_path),
            "inventory": str(inventory_path),
            "inventory_sha256": file_sha256(inventory_path),
            "aop_features": str(aop_path) if aop_checked else None,
            "aop_features_sha256": file_sha256(aop_path) if aop_checked else None,
        },
        "aop_checked": aop_checked,
        "counts": {
            "event_rows": len(events),
            "field_unit_years": len(unit_year),
            "unique_field_units": len(history),
            "current_support_rows": len(current_support_out),
            "unresolved_unique_units": len(unresolved),
        },
        "support_status_definitions": {
            "direct_native_polygon":
                "One current V11 protocol-appropriate polygon; native Step-06 polygon linkage is conceptually valid.",
            "parent_plot_reference":
                "Current V11 parent plot exists, but it is not the response footprint (currently SCBI birds).",
            "ambiguous_expected_support":
                "More than one current V11 protocol-appropriate polygon matched the field plotID; manual resolution required.",
            "current_other_geometry_only":
                "plotID exists in current V11, but not under the geometry required by this protocol.",
            "historical_or_retired":
                "field plotID has no current V11 representation and likely requires historical geometry recovery.",
        },
        "outputs": {k: str(v) for k, v in outputs.items() if k != "manifest"},
    }
    atomic_json(manifest, outputs["manifest"])

    print("\n=== 07A.1 unique field units + unit-years by site/taxon ===")
    print(taxon_site.to_string(index=False))

    print("\n=== 07A.1 unresolved historical/current-support units ===")
    if unresolved.empty:
        print("None.")
    else:
        cols = [
            "assemblage", "site", "plotID", "first_year", "last_year",
            "n_years", "years", "support_status",
            "n_any_inventory_candidates",
        ]
        print(unresolved[cols].to_string(index=False))

    print("\n=== 07A.1 site-year QC rows with incomplete direct current support ===")
    incomplete = site_year[
        site_year["n_direct_native_polygon"] < site_year["n_field_units"]
    ]
    if incomplete.empty:
        print("None.")
    else:
        cols = [
            "site", "year", "assemblage", "n_field_units",
            "n_direct_native_polygon", "n_parent_plot_reference",
            "n_current_other_geometry_only", "n_historical_or_retired",
            "n_ambiguous_expected_support",
        ]
        print(incomplete[cols].to_string(index=False))

    if aop_checked:
        print("\n=== 07A.1 direct current unit-years with usable HSI+CHM pair ===")
        aop_rollup = (
            unit_year[unit_year["support_status"].eq("direct_native_polygon")]
            .groupby(["assemblage", "site"], dropna=False)
            .agg(
                direct_unit_years=("plotID", "size"),
                aop_present=("direct_aop_present", "sum"),
                usable_pair=("direct_aop_pair_ready", "sum"),
            )
            .reset_index()
        )
        print(aop_rollup.to_string(index=False))

    print("\nStep 07A.1 complete.")
    print("Review 07a1_historical_or_unresolved_units.csv before 07B.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
