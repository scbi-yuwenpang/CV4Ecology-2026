# Linking Spectral–Structural Heterogeneity, Biodiversity, and Ecosystem Function Using NEON

This repository contains the code, notebooks, configuration, documentation, and reproducible analysis workflow for a NEON-based research project linking airborne remote sensing, field biodiversity observations, and ecosystem flux measurements.

## Scientific focus

The project asks:

> How do remotely observable dimensions of vegetation—spectral state, three-dimensional structure, and spatial heterogeneity—relate to biodiversity and ecosystem function, and can computer-vision representations improve these linkages?

The current conceptual framework is:

**environmental forcing → vegetation/ecological state → ecosystem function**

with vegetation/ecological state represented by:

- spectral information from NEON AOP hyperspectral imagery;
- 3-D vegetation structure from NEON LiDAR-derived products;
- spatial context and texture from NEON high-resolution RGB imagery;
- field-observed biodiversity and vegetation structure;
- phenology and related ecological measurements where available.

Primary ecosystem-function responses are expected to include GPP and NEE, with water/energy flux variables considered where appropriate.

## Study sites

Initial development site:

- SCBI — Smithsonian Conservation Biology Institute

Potential multi-site extension:

- SCBI
- HARV — Harvard Forest
- BART — Bartlett Experimental Forest
- MLBS — Mountain Lake Biological Station

The site list is a working plan. Temporal overlap among AOP, field, and flux observations must be verified before final analysis.

## Repository philosophy

GitHub stores the **analysis recipe**, not the full NEON archive.

Tracked here:

- Python source code
- Jupyter notebooks
- configuration files
- data manifest and metadata
- tests
- selected small example data
- manuscript-ready figures/tables when appropriate

Not tracked here:

- raw NEON AOP imagery
- raw LiDAR products
- raw flux archives
- large intermediate rasters
- large model checkpoints
- private credentials or local machine paths

Large data should remain on local or institutional storage, with acquisition metadata recorded in `configs/data_manifest.csv` and/or `docs/data_dictionary.md`.

## Project structure

```text
.
├── README.md
├── .gitignore
├── environment.yml
├── configs/
│   ├── data_manifest.csv
│   └── paths.example.yml
├── docs/
│   └── data_dictionary.md
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_aop_plot_matching.ipynb
│   ├── 03_spectral_features.ipynb
│   ├── 04_structure_features.ipynb
│   ├── 05_biodiversity.ipynb
│   ├── 06_flux_matching.ipynb
│   └── 07_cv_model.ipynb
├── src/
│   ├── io.py
│   ├── spatial.py
│   ├── spectral.py
│   ├── structure.py
│   ├── biodiversity.py
│   ├── flux.py
│   ├── features.py
│   ├── models.py
│   └── validation.py
├── scripts/
│   ├── download_neon.py
│   ├── build_features.py
│   ├── train_model.py
│   └── run_analysis.py
├── tests/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── external/
├── models/
├── results/
│   ├── tables/
│   └── cache/
├── figures/
│   ├── exploratory/
│   └── manuscript/
└── docs/
```

## Environment

The intended project environment is a Conda environment named `python-gis-2026` unless the environment comparison shows that `cv4eco` is a better starting point.

The repository includes an `environment.yml` that should be kept focused on packages actually required by the project.

### Recreate the environment

```bash
conda env create -f environment.yml
conda activate cv4eco-2026
```

If the environment already exists:

```bash
conda env update -f environment.yml --prune
```

## Data access

NEON data are authoritative external inputs. The data manifest records:

- NEON product ID
- site
- year / date range
- spatial scale
- intended use
- local storage location
- acquisition date
- product/release version when relevant

Before publication, rerun the data inventory and record the exact product releases used.

## Reproducibility workflow

```text
raw NEON data
      ↓
quality control + spatial matching
      ↓
derived spectral / structural / biodiversity features
      ↓
flux-footprint matching
      ↓
baseline statistical / ML models
      ↓
computer-vision models
      ↓
spatial / cross-site validation
      ↓
results + figures
```

The goal is to keep exploratory reasoning in notebooks while moving reusable functions into `src/` and repeatable batch operations into `scripts/`.

## Current research questions

### RQ1
How well do airborne spectral and structural observations represent biological diversity and vegetation organization?

### RQ2
Which dimensions of vegetation state best explain variation in ecosystem function?

### RQ3
Does computer vision capture ecological information that conventional remote-sensing features miss?

## Data and code policy

Do not commit credentials, private NEON access information, internal project data, or partner-restricted material. Use local environment variables or approved institutional storage for anything that cannot be public.
