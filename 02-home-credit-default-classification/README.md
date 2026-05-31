# 02 - Home Credit Default Risk (Classification)

Predict whether a loan applicant will default (`TARGET = 1`) using the Home Credit Default Risk data. This is a credit-scoring problem, so I scored it the way banks actually score these models: with the Gini coefficient (`Gini = 2 * AUC - 1`) instead of plain accuracy, which is misleading when the classes are this unbalanced.

| | |
|---|---|
| Type | Binary classification (imbalanced) |
| Target | `TARGET`: 1 = payment trouble, 0 = repaid |
| Class balance | ~8% default, so heavily unbalanced |
| Dataset | 307,511 applications, 122 columns ([Home Credit Default Risk, Kaggle](https://www.kaggle.com/c/home-credit-default-risk)) |
| Notebooks | `ml_home_credit_classification.ipynb`, `dl_home_credit_ann_classification.ipynb` |

## Why this fits me

This project sits right between machine learning and banking / credit risk, which is the area I'm most interested in. Models like this feed into real lending decisions, so the choices here (Weight-of-Evidence encoding, ranking by Gini, probability outputs) follow how actual credit scorecards are built.

## Classic ML (`ml_home_credit_classification.ipynb`)

One main idea in this notebook: each type of model gets its own data prep, because what helps a linear model can hurt a tree model.

1. Data prep: 122 columns, sampled to 100k rows to keep experiments fast; dropped columns with too many missing values; split numeric and categorical.
2. Encoding per model:
   - Weight-of-Evidence (WoE) for Logistic Regression. This is the standard trick in credit scorecards. It turns each category into its log-odds of default, which is easy to read and explain.
   - Label encoding for KNN.
   - Built-in categorical handling for CatBoost (no manual encoding).
3. Feature selection: filtered by correlation with the target, and by correlation between features.
4. Models: Logistic Regression, KNN, Random Forest, XGBoost, LightGBM, CatBoost, and a CatBoost version using built-in categorical features. Optuna tuned the strongest ones (using ROC-AUC).
5. Scoring: every model is measured by Gini on both train and test, and I watch the gap for overfitting.

### Results (test set, Gini)

| Model | Test Gini | Train Gini | Note |
|-------|:---------:|:----------:|------|
| CatBoost (built-in categoricals) | 0.486 | 0.677 | Best on new data |
| LightGBM | 0.485 | 0.837 | Tied on test |
| CatBoost (encoded) | 0.475 | 0.724 | |
| Random Forest | 0.473 | 0.813 | |
| XGBoost | 0.425 | 0.969 | Overfits the train set |
| Logistic Regression (WoE) | 0.227 | 0.230 | Simple, easy-to-explain baseline |
| KNN | 0.164 | 0.808 | Weak / overfits |

A test Gini of ~0.49 is the same as AUC ~0.74, which is a solid result on this well-known dataset. CatBoost with built-in categorical handling did best and overfit the least. I kept the WoE logistic model as a simple, easy-to-explain baseline.

## Deep learning (`dl_home_credit_ann_classification.ipynb`)

The same problem with a neural network, scored on the same Gini so the comparison is fair:

- Layers: `Dense(32, relu)` -> `Dense(16, relu)` -> `Dense(1, sigmoid)`
- Training: Adam, binary crossentropy loss, AUC metric, early stopping on validation AUC
- Tuning: Optuna over the architecture, optimizer, learning rate, epochs, and batch size

### Results (test set)

| Model | Test AUC | Test Gini | Train Gini |
|-------|:--------:|:---------:|:----------:|
| Default ANN | 71.5% | 0.430 | 0.593 |
| Tuned ANN (Optuna) | 73.2% | 0.464 | 0.524 |

The tuned network (Gini ~0.46) is close to the boosting models and overfits less than the default one, but the boosting models still come out slightly ahead. That's a realistic result for this kind of data.

## What I practiced

Working with unbalanced data, Weight-of-Evidence encoding, scoring credit models with Gini, giving each model its own prep, gradient boosting (XGBoost / LightGBM / CatBoost), built-in categorical features, Optuna tuning, comparing classic ML with deep learning on the same task, and some banking domain knowledge.

## How to run

1. Download the application data from [Kaggle](https://www.kaggle.com/c/home-credit-default-risk) (`application_train.csv`) and save it as `data/application.csv`.
2. Run either notebook from start to finish.

The datasets are not included in the repo (too large, plus competition rules).
