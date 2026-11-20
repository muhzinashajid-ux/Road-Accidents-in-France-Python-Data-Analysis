# Road Accidents in France — Python Data Analysis

## Overview

An ongoing data-science project undertaken as part of my
Python boot camp at Liora Coding School.

The project examines recorded injury severity among road users
in France using multi-year road-user and location datasets.

## Project status

Work in progress.

The current notebook covers data preparation, data-quality
assessment and exploratory analysis.

Modelling and model evaluation are planned and are not yet
included.

## Research questions

- How are recorded injury outcomes distributed?
- How does the proportion killed or hospitalised vary by age,
  road-user role, road category and road surface?

## Current work

- Importing and inspecting annual datasets
- Preparing variables and assessing data quality
- Documenting merging and record-preservation decisions
- Exploring patterns in recorded injury severity
- Documenting analytical assumptions and limitations

## Tools

Python, pandas, NumPy, Matplotlib and Jupyter Notebook.

## Repository contents

- `Road-accidents-in-France_data-cleaning_Python.ipynb`:
  data preparation and exploratory-analysis notebook.

## Data availability

## Data source and access

This project uses French road-accident data published by the
Ministère de l’Intérieur on data.gouv.fr, extracted from the
national BAAC road-accident database administered by ONISR.

Source:
https://www.data.gouv.fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025

Licence: Licence Ouverte / Open Licence.

### Download instructions

1. Open the source page above.
2. In the dataset's files section, locate the annual CSV files.
3. For this notebook, obtain the Usagers (road users) and
   Lieux (accident locations) files for 2019–2025.
4. Download and extract the files if necessary.
5. Check the filenames against those listed in the notebook's
   “How to run” section.

### Local setup

The current notebook uses `DATA_DIR = Path('.')`.

Place the required input files in the same folder as the
notebook and run it with that folder as the working directory.

The expected annual filenames follow these patterns:

- `usagers-YYYY.csv`
- `lieux-YYYY.csv`

Replace YYYY with each required year.

### Reproducibility note

The notebook refers to prepared location files and supplementary
project files, including `2024-data.csv` and `DATA-AUDIT.xlsx`.

The public source link above does not, by itself, provide the
preparation steps or establish the availability of these exact
project-specific inputs. Additional instructions are needed
before the notebook can be reproduced from the public data alone.

Input datasets are not stored in this repository because of
their size.

## Interpretation and limitations

The unit of analysis is a source road-user record, not an accident
or a uniquely identified person across the entire study period.

No traffic-exposure denominator is available. The analysis
therefore describes injury severity among recorded road users,
not accident risk per journey.

## My contribution

## My contribution

This is a group project. I wrote the code and coordinated the data-cleaning, preparation and exploratory-analysis stage presented in this notebook. Modelling and model evaluation are planned for the next phase.

## Next steps

- Complete modelling and evaluation
- Finalise findings and visualisations
- Add verified data-access and execution instructions
