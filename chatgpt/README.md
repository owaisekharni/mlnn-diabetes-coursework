# Diabetes model comparison

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

Install the packages listed in requirements.txt. Keep the original workbook in the data folder next to this folder. From this folder, run:

```sh
python3 run_models.py
```

The script tidies the workbook and removes repeated records. It compares a forest and a boosting model with their usual settings and with settings chosen on the training data. It saves the figures in plots and the scores in results_summary.json.

PR AUC shows how well the model finds positive records while keeping its positive calls accurate. Specificity is the share of negative records correctly called negative.
