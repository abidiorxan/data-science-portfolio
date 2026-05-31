# 01 - Avito Deal Probability Prediction (Regression)

Predict the chance that a classified ad leads to a deal (`deal_probability`, a number between 0 and 1), using data from the Avito Demand Prediction Challenge on Kaggle. I solved it two ways, once with classic machine learning and once with a neural network, so the two can be compared on the same data.

| | |
|---|---|
| Type | Regression |
| Target | `deal_probability` between 0 and 1 |
| Dataset | ~752k ads, 16 raw columns ([Avito Demand Prediction, Kaggle](https://www.kaggle.com/c/avito-demand-prediction)) |
| Notebooks | `ml_avito_regression.ipynb`, `dl_avito_regression.ipynb` |

## Why this one is interesting

`deal_probability` is hard to predict. In the original competition, the top teams got most of their edge from the ad images and text, not from the table columns. So this project is really a test of doing the basics well: clean data, no leakage, and a fair comparison. The score won't be huge, and that's expected.

## Classic ML (`ml_avito_regression.ipynb`)

A full table-data pipeline on all ~752k rows:

1. Feature engineering (16 columns turned into 57)
   - date parts from the activation date (day, month, weekday, weekend flag)
   - text features from the title and description (length, word count, digit count, capital-letter ratio)
   - price stats grouped by category, parent category, region, city, and user type
   - user activity (ads per user, categories per user, ad counts per category/region/city)
   - price compared to the category and region average
2. Missing values: filled with group medians (by category, then parent category, then overall).
3. Outliers: capped with the IQR method on 43 numeric columns.
4. Distribution checks: a normality test showed the data isn't normal, so I used Spearman correlation. Very skewed columns were log-transformed.
5. Encoding: smoothed target encoding for high-cardinality columns (category, params, city), frequency encoding for region, one-hot for the rest.
6. Feature selection: dropped weakly correlated columns, removed highly correlated pairs, and checked VIF for multicollinearity.
7. Scaling and PCA: StandardScaler, then PCA (54 to 27 components, keeping ~95% of the variance) as an alternative.
8. Models and tuning: Linear Regression, Random Forest (tuned with RandomizedSearchCV), KNN (tuned with Optuna), plus XGBoost, LightGBM, and CatBoost.

### Results (test set)

| Model | R² (%) | RMSE | MAE | Train-test R² gap |
|-------|:------:|:----:|:---:|:-----------------:|
| Random Forest (all features) | 23.6 | 0.228 | 0.153 | 11.4 |
| XGBoost | 22.9 | 0.229 | 0.154 | 1.3 |
| LightGBM | 22.6 | 0.230 | 0.155 | 0.6 |
| CatBoost | 21.8 | 0.231 | 0.156 | ~0 |
| Random Forest (tuned) | 20.7 | 0.233 | 0.159 | 0.4 |
| Linear Regression | 18.3 | 0.236 | 0.162 | ~0 |
| KNN (tuned, sample) | 17.2 | 0.238 | 0.165 | 3.6 |

The boosting models (XGBoost, LightGBM, CatBoost) hold up best: about the same accuracy as the Random Forest but with a much smaller gap between train and test. The most useful features were the target-encoded category and param columns and the user-activity ones.

For context: an RMSE of ~0.228 is close to a 5th-place competition solution (~0.219) and better than some full write-ups online (~0.231). The top teams only went lower by adding image and text features, which I didn't use here.

## Deep learning (`dl_avito_regression.ipynb`)

The same prep on a 150k-row sample (so it trains faster), then a simple neural network:

- Layers: `Dense(32, relu)` -> `Dense(16, relu)` -> `Dense(1, relu)`
- Training: Adam, MSE loss, MAE metric, early stopping on validation loss
- Tuning: Optuna searched layer sizes, optimizer, learning rate, epochs, and batch size

### Results (test set)

| Model | R² (%) | RMSE | MAE |
|-------|:------:|:----:|:---:|
| Default ANN | 19.8 | 0.232 | 0.158 |
| Tuned ANN (Optuna) | 20.6 | 0.231 | 0.154 |

On this kind of table data, the tuned network ends up in the same range as the linear and boosting models. That's a useful, honest result: a neural net isn't automatically better on structured data of this size.

## What I practiced

Building a full table-data pipeline, feature engineering on a large dataset (~750k rows), checking for multicollinearity (VIF, Spearman), target encoding, PCA, comparing several models, tuning with Optuna and RandomizedSearchCV, spotting overfitting from train/test gaps, and a basic Keras regression model.

## How to run

1. Download the data from [Kaggle](https://www.kaggle.com/c/avito-demand-prediction) and save it as `data/regression_avito_deals.xlsx`.
2. Open either notebook and run all cells. The data is cached to Parquet on the first run, so re-runs are faster.

The datasets are not included in the repo (too large, plus competition rules).
