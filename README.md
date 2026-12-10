# Germany Electricity Consumption Forecasting

## Live Demo

Check out the dashboard here: [Germany Electricity Load Dashboard](https://german-electricity-forecasting-ahxbk2pxjvcbpcty4nam4n.streamlit.app/)

## Video Demonstration

[Video demonstration coming soon]

## About the Project

This project is about analysing electricity consumption in Germany and using machine learning to predict electricity demand.

I wanted to explore how electricity demand changes over time, whether there are noticeable daily and weekly patterns, and how historical data can be used to predict future grid load. I also wanted to put the model into a simple dashboard so that the results could be explored interactively.

The project covers data cleaning, analysis, feature engineering, model training, evaluation and dashboard development.

## The Problem

Electricity demand is not the same every hour or every day. It changes depending on different patterns and factors, making it important to understand how demand behaves and how it can be predicted.

In this project, I use historical electricity data to explore these patterns and build a machine learning model that predicts grid load in Germany.

## Project Goals

- Clean and prepare the electricity dataset.
- Explore electricity demand patterns over time.
- Create useful features for forecasting.
- Train and compare machine learning models.
- Evaluate the models and improve their performance through tuning.
- Build an interactive dashboard to explore the data and make predictions.

## Dataset

- **Source:** SMARD – German electricity market data platform
- **Website:** [SMARD Data Download](https://www.smard.de/en/downloadcenter)
- **Country:** Germany
- **Period:** 1 January 2024 – 31 December 2025
- **Frequency:** Hourly
- **Target variable:** Grid load (MWh)

The dataset contains several electricity-related variables, including grid load, grid load including hydro pumped storage, hydro pumped storage and residual load.

For this project, grid load was selected as the target variable for prediction.

**Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0), subject to the applicable SMARD data-use terms.

## Tools Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Steps

1. **Data Cleaning** – I checked the dataset, handled the data preparation and made sure it was ready for analysis.
2. **Exploratory Data Analysis** – I explored electricity demand patterns and how load varies over time.
3. **Feature Engineering** – I created time-based features and lag features to help the models learn from previous electricity demand.
4. **Model Training** – I trained Linear Regression and Random Forest models.
5. **Model Evaluation** – I compared the models using MAE, RMSE and R².
6. **Hyperparameter Tuning** – I tuned the Random Forest model to improve its performance.
7. **Dashboard Development** – I built an interactive dashboard using Streamlit.
8. **Deployment** – I deployed the dashboard so it can be accessed online.

## Feature Engineering

I created the following features to help the model capture electricity demand patterns:

| Feature | Description |
|---|---|
| `hour` | Hour of the day |
| `day_of_week` | Day of the week |
| `month` | Month of the year |
| `is_weekend` | Indicates whether the day is a weekend |
| `lag_1` | Load from the previous hour |
| `lag_24` | Load from 24 hours earlier |
| `lag_168` | Load from the same hour one week earlier |

These features were created to give the models information about time and previous electricity demand.

## Model Results

I tested two models: Linear Regression and Random Forest Regressor. To evaluate them, I used chronological time-series cross-validation.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1,429.58 | 1,848.07 | 0.9530 |
| Random Forest | 648.76 | 874.27 | 0.9891 |

The Random Forest model performed better than Linear Regression across the cross-validation folds.

### Random Forest Tuning

I used RandomizedSearchCV with TimeSeriesSplit to find a better set of parameters for the Random Forest model.

The best parameters were:

```python
{
    'n_estimators': 300,
    'min_samples_split': 2,
    'min_samples_leaf': 1,
    'max_depth': 20
}
```

The best cross-validation MAE was **668.34 MWh**.

### Final Evaluation

After tuning, I evaluated the model on a chronological holdout test set.

| Metric | Result |
|---|---:|
| MAE | 564.88 MWh |
| RMSE | 762.62 MWh |
| R² | 0.9932 |

The final model achieved an R² of 0.9932 on the test data, with relatively low prediction errors compared with the scale of the electricity load values. The final test results are reported separately from the cross-validation results because the test dataset was kept separate from model training and hyperparameter tuning.

## Dashboard

The dashboard allows users to:

- View an overview of electricity load.
- Explore weekly electricity demand patterns using a heatmap.
- Compare load distributions across weekdays.
- Explore historical load over a selected date range.
- Adjust input features and generate a prediction.
- Compare the prediction with historical load context.

The dashboard was built with Streamlit and deployed using Streamlit Community Cloud. The prediction is generated using user-provided input values.
The comparison with historical average load provides additional context and does not represent an automatic hourly forecast.


## Repository Structure

```text
german-electricity-forecasting/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── raw/
│   │   └── energy_consumption.csv
│   │
│   └── processed/
│       ├── electricity_cleaned.csv
│       └── electricity_featured.csv
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modelling.ipynb
│
├── results/
│   ├── figures/
│   │   ├── actual_vs_predicted.png
│   │   └── daily_load.png
│   │
│   └── tables/
│       └── final_model_results.csv
│
├── src/
│   └── save_model.py
│
├── .gitignore
├── README.md
├── app.py
└── requirements.txt
```


## How to Run the Application

Follow these steps to run the Streamlit dashboard locally.

**1. Clone the repository**

```bash
git clone https://github.com/Lhayoo-rana/german-electricity-forecasting.git
```

**2. Navigate to the project directory**

```bash
cd german-electricity-forecasting
```

**3. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

The dashboard will open in your default web browser.

**Note:** Ensure that the required dataset files are available in the appropriate project directories before running the application.

## Project Status

The main stages of the project have been completed, including data cleaning, feature engineering, model training, evaluation, tuning and dashboard deployment.

The dashboard is available through the live demo link at the top of this README.

## Data Source and Attribution

The electricity data used in this project comes from **SMARD**, the German electricity market data platform.

- [SMARD Data Download](https://www.smard.de/en/downloadcenter)
- [SMARD Data Use Information](https://www.smard.de/en/all-about-our-data-download-section-210130)

The data is used in accordance with the applicable SMARD data-use terms and licence.

