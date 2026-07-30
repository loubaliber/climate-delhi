# Data Science Assessment — Delhi Daily Climate

*by Lourenz Baliber*

An exploratory data analysis and regression modeling notebook that predicts daily mean temperature in Delhi using the [Daily Climate Time Series dataset](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data) (2013–2017) from Kaggle.

## Overview

The dataset ships as a pre-split time series: a **train** set (2013–2016) and a **test** set (Jan–Apr 2017). The notebook walks through cleaning, exploring, engineering features from, and modeling this data to predict `meantemp` (daily mean temperature).

## Contents

1. **Loading Data** — Downloads the dataset via `kagglehub` and loads the train/test CSVs.
2. **Exploratory Data Analysis (EDA)** — Checks shape, dtypes, missing values, and summary statistics. Identifies physically implausible `meanpressure` readings (values far outside the normal 980–1050 hPa range).
3. **Data Cleaning** — Converts `date` to datetime; flags and linearly interpolates invalid pressure readings.
4. **Data Visualization** — Time series plots, distribution histograms, a correlation heatmap, monthly boxplots, a 7-day rolling average, and regression scatterplots against `meantemp`.
5. **Feature Engineering** — Encodes `month` cyclically using sine/cosine transforms so December and January are treated as adjacent.
6. **Model Development & Comparison** — Trains four models (Linear Regression, Ridge Regression, Random Forest, Gradient Boosting) inside `scikit-learn` Pipelines with `MinMaxScaler`, tuned via `GridSearchCV`.
7. **Model Evaluation** — Compares models against a mean-baseline using MAE, RMSE, and R²; visualizes predicted vs. actual temperature and Random Forest feature importances.
8. **Summary and Findings** — Key takeaways and recommendations for further work.

## Features Used

| Feature | Description |
|---|---|
| `humidity` | Daily humidity (g water vapor / m³ air) |
| `wind_speed` | Daily wind speed (kmph) |
| `meanpressure` | Daily mean atmospheric pressure (cleaned) |
| `month_sin`, `month_cos` | Cyclical encoding of month |

Target: `meantemp` (°C)

## Key Findings

- Delhi's daily mean temperature follows a strong, repeatable seasonal cycle, peaking around May–June.
- After cleaning, `meanpressure` and `humidity` are the strongest predictors of `meantemp`; `wind_speed` contributes little.
- **Ridge Regression** and plain **Linear Regression** performed best on the test set, outperforming Random Forest and Gradient Boosting — the tree-based models likely overfit seasonal patterns from 2013–2016 that didn't generalize to the 2017 test window.
- This suggests the underlying relationship is largely linear, and added model complexity isn't automatically beneficial on a dataset this size.

## Recommendations for Further Work

- Add lagged temperature features (e.g., previous day's `meantemp`) to exploit day-to-day autocorrelation.
- Try dedicated time-series models such as ARIMA or Prophet.

## Requirements

```
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
kagglehub
```

## Usage

1. Install dependencies: `pip install numpy pandas matplotlib seaborn scipy scikit-learn kagglehub`
2. Run the notebook top to bottom in Jupyter. The dataset is automatically downloaded from Kaggle via `kagglehub` on first run (a Kaggle account/API access may be required).

## Data Source

[Daily Climate Time Series Data — Kaggle](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data/data)
