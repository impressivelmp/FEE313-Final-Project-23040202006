# FEE313 Machine Learning Final Project

İstanbul Topkapı Üniversitesi, FEE313 Machine Learning — Mehmet Akif Çetinkaya (`23040202006`)

This project builds a custom PyTorch multilayer perceptron (MLP) to predict whether a bank client will subscribe to a term deposit before an outbound marketing call begins. It compares 6 manual MLP configurations and 6 Random Search configurations against a majority-class `DummyClassifier` and an L2-regularized `LogisticRegression` baseline on `bank-additional.csv`. All preprocessing is fitted only on training splits, and the selected model is refitted across three seeds and evaluated once on the held-out test set.

## Dataset

The data comes from the UCI Bank Marketing repository (https://doi.org/10.24432/C5K306, archive: https://archive.ics.uci.edu/static/public/222/bank+marketing.zip). Only `bank-additional.csv` inside `bank-additional.zip` is used (4,119 rows, 21 semicolon-delimited columns, 19 input features after checking for exact duplicates and dropping `duration`). If `data/bank-additional.csv` is not present locally, the notebook downloads and extracts it automatically.

## Random Seeds

Seeds are derived from the last five digits of student ID `23040202006` (`02006` -> `2006`):

- `S1 = 4032` (`2006 + 2026`): 60/20/20 stratified splits, Random Search sampling, baselines, candidate runs, and primary final MLP
- `S2 = 4033` (`S1 + 1`): second final refit MLP
- `S3 = 4034` (`S1 + 2`): third final refit MLP

## Environment

Experiments were run on CPU with the following package versions:

- Python 3.14.6
- torch 2.16.0+cpu
- scikit-learn 1.9.0
- pandas 3.0.3
- numpy 2.4.6
- matplotlib 3.11.0
- seaborn 0.13.2
- requests 2.34.2

## Repository Files

- `23040202006_Final_Project.ipynb`: executed notebook with all code, outputs, and figures
- `23040202006_Final_Report.pdf`: final report covering EDA, methodology, results, and error analysis
- `experiment_results.csv`: complete log of all 19 runs (baselines, 12 MLP candidates, and 3 final MLP seeds)
- `README.md`: project overview and reproduction steps
- `data/`: extracted `bank-additional.csv`, saved Stage 5 test predictions, and summary JSON
- `figures/`: exported 300 dpi figures used in the report

## Results Summary

- Selected model: `R1` from Random Search with hidden units `(64, 32)`, `tanh`, `AdamW`, `lr=0.01`, `batch_size=32`, `MinMaxScaler`, and `best_epoch=4`
- Validation AP: `0.4821` for `R1` (`0.4815` for manual reference `M1`, `0.4700` for Logistic Regression, `0.1092` for Dummy)
- Test AP (`n = 824`): `0.5188` for primary MLP `S1` vs `0.5183` for Logistic Regression and `0.1092` for Dummy
- Three-seed test stability (`S1`–`S3`, `ddof=1`): mean AP `0.5176 ± 0.0017`

## How to Run

Locally with Python 3 and Jupyter:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install scikit-learn pandas numpy matplotlib seaborn requests jupyter nbconvert
jupyter nbconvert --to notebook --execute --inplace 23040202006_Final_Project.ipynb
```

You can also open `23040202006_Final_Project.ipynb` in Jupyter Notebook and run all cells in order.

In Google Colab, upload `23040202006_Final_Project.ipynb` and select Runtime -> Run all in a fresh CPU session.
