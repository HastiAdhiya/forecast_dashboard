# Call Volume Forecasting System

## Overview

This project forecasts daily call volumes using Facebook Prophet and provides a Flask-based web dashboard for generating future forecasts.

The system performs:

* Data cleaning and preprocessing
* Missing date detection and handling
* Time series forecasting using Prophet
* Holdout validation using MAE and RMSE
* Interactive forecast generation through a web interface

---
## Project Structure

project/

├── app.py

├── data_pre.py

├── train.py

├── requirements.txt

├── README.md

├── prophet_model.pkl

├── data/

│   ├── call_data.csv

│   └── Final_call_data.csv

├── templates/

│   └── index.html

---
## Installation
### Create Virtual Environment

```bash
python -m venv env
```
### Activate Environment

Windows
```bash
env\Scripts\activate
```
### Install Dependencies

```bash
pip install -r requirements.txt
```
---
## Run Application

### Step 1 – Data Preparation

```bash
python data_pre.py
```
This script:

* Loads raw call volume data
* Removes invalid records
* Detects missing dates
* Fills missing dates using interpolation
* Saves cleaned data

---
### Step 2 – Train Forecasting Model

```bash
python train.py
```
This script:

* Creates a 30-day holdout dataset
* Trains Prophet model
* Calculates MAE and RMSE
* Trains final model on complete dataset
* Saves model as prophet_model.pkl
---

### Step 3 – Start Flask Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```
---
## Missing Date Handling

A complete daily date range is generated using Pandas.
Missing dates are detected by comparing the dataset dates with the complete calendar sequence.
Missing call volumes are filled using linear interpolation.
Reason:
Linear interpolation preserves trend continuity and avoids introducing artificial spikes into the dataset.

## Prophet Hyperparameter Tuning

The following parameter was tuned:

```python
changepoint_prior_scale = 0.3
```

Reason:
This parameter controls trend flexibility.
Lower values produce smoother forecasts and reduce the risk of overfitting.

## Holdout Validation
The most recent 30 days are reserved as a holdout dataset.
Metrics used:

### MAE

Mean Absolute Error
Measures average prediction error.

### RMSE

Root Mean Squared Error
Penalizes larger forecasting errors more heavily.

Example Output:

```text
MAE  : XX.XX
RMSE : XX.XX
```

Replace with actual values generated from train.py.
---
## Dashboard Features

The dashboard supports:

* User-defined forecast horizon
* Dynamic forecast generation
* Forecast values
* API-based interaction without retraining

---

## Future Improvements

* Hyperparameter optimization using cross-validation
* Holiday and special event effects
* Docker containerization
* Automated model retraining pipeline
* Interactive Plotly visualizations

---
## Technologies Used

* Python
* Pandas
* Prophet
* Flask
* Scikit-learn
* Joblib
