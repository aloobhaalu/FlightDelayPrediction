# Airline Delays — Quick Start

This repository/notebook predicts U.S. flight departure delays using the **2019 Airline Delays & Cancellations** dataset.

> https://www.kaggle.com/datasets/threnjen/2019-airline-delays-and-cancellations?resource=download


## 1) Get the data (ALL COLUMNS)

Dataset: *2019 Airline Delays and Cancellations* on Kaggle.

- Go to the dataset page and download the full CSV with all columns.
- You should end up with a file similar to: `full_data_flightdelay.csv`. If your filename differs, just update the `csv_path` in the notebook.


## 2) Environment & dependencies

You can run this notebook in Google Colab or locally.

### Option A — Google Colab
- Open the notebook: `preprocessing.ipynb` in Colab.
- The first cell installs `imbalanced-learn` and imports required libraries.
- When prompted in the “Upload ZIP” cell, upload a ZIP that contains your CSV.
  - The cell will extract your upload into `/content/airline_data`.
  - By default, the notebook looks for:  
    ```python
    csv_path = "/content/airline_data/full_data_flightdelay.csv.zip"
    ```
  - If your CSV has a different name, update `csv_path` accordingly.

### Option B - Run locally (Jupyter/VS Code)
- Python 3.9+ is recommended.
- Install dependencies:
  ```bash
  pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn
  ```
- Put your CSV somewhere accessible and update the `csv_path` variable near the top of the notebook, e.g.:
  ```python
  csv_path = "/path/to/your/full_data_flightdelay.csv.zip"
  ```
- Skip the Google Colab upload/extract cell when running locally.

## 3) How to run

1. Open `preprocessing.ipynb`.
2. Run all cells in order from top to bottom.
3. If you see a `FileNotFoundError`, double‑check `csv_path` and that you downloaded the full CSV.

## 4) Notebook structure

Below is a brief map of what each part of the notebook does:

1. **Setup & Imports**  
   Installs `imbalanced-learn` (if needed) and imports core libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imblearn`, `xgboost`.

2. **(Colab only) Data upload & extraction**  
   - Uses `google.colab.files.upload()` to accept a ZIP.
   - Unzips into `/content/airline_data` so the next step can read the CSV.

3. **Load the dataset**  
   - Reads `/content/airline_data/full_data_flightdelay.csv` into a DataFrame.
   - Prints shape and shows a quick preview.

4. **Time‑aware split**  
   - Sorts by `MONTH` and `DAY_OF_WEEK` to preserve temporal ordering.
   - Splits into an 80% **train** (earlier) and 20% **test** (later) split.
   - Separates features (`X_*`) and target (`y_*` where target is `DEP_DEL15`).

5. **Preprocessing pipeline**  
   - **Numeric features** (e.g., `CONCURRENT_FLIGHTS`, `NUMBER_OF_SEATS`, weather columns like `PRCP`, `TMAX`, etc.) are scaled with `StandardScaler`.
   - **Categorical features** (e.g., `MONTH`, `DAY_OF_WEEK`, `DEP_TIME_BLK`, `CARRIER_NAME`, airports, etc.) are one‑hot encoded with `OneHotEncoder(handle_unknown="ignore")`.

6. **Model training (XGBoost)**  
   - Trains an `XGBClassifier` (hist tree method, tuned depth/learning rate).
   - Uses `scale_pos_weight` for class imbalance.
   - Collapses rare airport categories into `OTHER` (top‑20 kept) to avoid bloated one‑hot expansion.

7. **Evaluation & visualization**  
   - Generates probability predictions and a 0.50 threshold label by default.
   - Prints **ROC‑AUC**, a **classification report**, and interprets key metrics (precision/recall for delays, false alarms, missed delays).
   - Plots a few simple visualizations to illustrate predictions vs. thresholds and examples.

## 5) Expected inputs/outputs

- **Input**: `full_data_flightdelay.csv` with all required columns from Kaggle.
- **Output**: Console metrics (ROC‑AUC, precision/recall/F1), confusion‑matrix‑style counts, and plots illustrating model behavior.

## 6) Troubleshooting

- **KeyError / column not found**: Ensure you downloaded the full dataset and didn’t drop columns.
- **FileNotFoundError**: Fix `csv_path` or upload the CSV correctly (Colab ZIP step).
- **xgboost not found**: `pip install xgboost` (or re‑run the first cell in Colab).

## 7) Repro tips

- For reproducibility, the model uses `random_state=42` where applicable.
- Keep the time-aware split intact to avoid unrealistic “peeking” into future months.
- Consider experimenting with:
  - `scale_pos_weight` (class imbalance)
  - decision threshold for delay alerts
  - adding/removing features cautiously (but keep schema consistent with preprocessing)
