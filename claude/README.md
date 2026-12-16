# MLNN study

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

Hello and welcome! This folder holds one script, run_models.py, that runs the whole diabetes study for you. It reads and cleans the workbook, compares random forest and XGBoost on two train and test splits, looks at the mistakes, and draws all the pictures.

## What you need

Python 3.12 or newer (it was tested on Python 3.12 and 3.13) and the packages listed in requirements.txt. Ask pip to install everything in that file and you are set.

## How to run

1. Put MLNN_assignment_data_2026A.xlsx in a folder called data, either right beside run_models.py or one level above it.
2. Open a terminal in the folder that contains run_models.py.
3. Type this command: python3 run_models.py

It takes about two and a half minutes. It runs on one thread, so your computer stays responsive.

## What you get

1. results_summary.json is written beside the script. It holds the real fitted settings, the scores and the confusion counts for every model, plus the cleaning counts. It is strict JSON, so any value that was not a finite number is saved as null.
2. test_scores.csv is also written beside the script, with the same scores as a simple table.
3. A folder called plots is created next to the script and holds seventeen grey scale PNG pictures.

## Good to know

The missing value flags are made in their own step right after the masking step and before the imputer.

Text markers such as a question mark or n/a are counted separately from cells that are truly blank, and the cleaning counts in the JSON show both.

The 81/19 and 66/34 splits overlap, so please treat them as two views of the same data and not as two independent experiments.

The seed is 661 everywhere, so a second run with the same package versions gives the same numbers.

Happy modelling!
