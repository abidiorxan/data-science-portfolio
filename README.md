# Data Science Portfolio - Orxan Abidi

> Machine learning and deep learning projects covering regression, classification, clustering, and computer vision. Each project is a standalone notebook with the full process: data cleaning, feature work, model comparison, and an honest look at the results.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-3860A8)

## About me

I'm an aspiring data scientist based in Baku, Azerbaijan. I'm especially interested in using machine learning for finance and credit risk. I try to build models the way they'd actually be used: clean data prep, a fair test setup, a few different models compared against each other, and a metric that fits the problem (for example, the Gini score for credit scoring instead of plain accuracy).

This repo is my portfolio. I built every project here from scratch, and each one runs from start to finish.

- Email: abidiorxan@gmail.com
- LinkedIn: https://www.linkedin.com/in/orxan-abidi-611502106/
- Location: Baku, Azerbaijan

## Projects

| # | Project | Type | Main tools | Best result |
|---|---------|------|------------|-------------|
| 01 | [Avito Deal Probability](./01-avito-deal-probability-regression) | Regression (ML + DL) | Feature engineering, target/frequency encoding, VIF, PCA, RF/XGB/LGBM/CatBoost, Keras ANN, Optuna | RF R² ~23.6%, RMSE ~0.228 on a hard target |
| 02 | [Home Credit Default Risk](./02-home-credit-default-classification) | Classification (ML + DL) | Weight-of-Evidence encoding, imbalanced data, gradient boosting, Keras ANN, Gini/AUC, Optuna | CatBoost Gini ~0.49 (AUC ~0.74); tuned ANN Gini ~0.46 |
| 03 | [Marketing Campaign Segmentation](./03-marketing-campaign-clustering) | Clustering | K-Means (elbow + silhouette), PCA, hierarchical clustering, segment profiling | 3 clear customer groups |
| 04 | [Facial Emotion Recognition](./04-facial-emotion-recognition-cnn-rnn) | Computer vision (DL) | CNN + RNN (LSTM/GRU) + ANN, image augmentation, gradient clipping, Optuna | ~92% test accuracy, 7 emotions |

> A note on results: I focused on doing things properly instead of chasing a high score. Some targets here (like Avito's deal_probability) are just hard to predict from table data alone. The real value is a clean, honest pipeline and a fair comparison between models, which is what you'd want on a real job.

## What this portfolio shows

- The full process, from raw data to a final model.
- Both classic ML and deep learning on the same problems, so you can see the trade-offs side by side.
- A metric that matches each problem: Gini for credit risk, R²/RMSE/MAE for regression, silhouette for clustering, accuracy for image classification.
- Careful testing: clear train/test splits, watching the gap between train and test to catch overfitting, and early stopping for neural nets.
- Hyperparameter tuning with Optuna and RandomizedSearchCV.
- Reproducible: fixed random seeds, a requirements file, and clear steps.

## Tools used

- Language and core: Python, NumPy, pandas
- Classic ML: scikit-learn, XGBoost, LightGBM, CatBoost
- Deep learning: TensorFlow / Keras
- Tuning: Optuna, RandomizedSearchCV
- Stats and feature checks: SciPy, statsmodels (VIF), Weight-of-Evidence encoding
- Plots: Matplotlib, Seaborn

## Folder structure

```
data-science-portfolio/
├── README.md                                  <- this file
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── 01-avito-deal-probability-regression/
│   ├── README.md
│   ├── ml_avito_regression.ipynb              <- classic ML
│   └── dl_avito_regression.ipynb              <- Keras ANN
│
├── 02-home-credit-default-classification/
│   ├── README.md
│   ├── ml_home_credit_classification.ipynb    <- WoE + boosting, Gini
│   └── dl_home_credit_ann_classification.ipynb
│
├── 03-marketing-campaign-clustering/
│   ├── README.md
│   └── marketing_campaign_clustering.ipynb
│
└── 04-facial-emotion-recognition-cnn-rnn/
    ├── README.md
    └── facial_emotion_recognition.ipynb
```

## How to run

```bash
# 1. Clone
git clone https://github.com/abidiorxan/data-science-portfolio.git
cd data-science-portfolio

# 2. (Recommended) make a virtual environment
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 3. Install the libraries
pip install -r requirements.txt

# 4. Add the data
#    The datasets are not in the repo (too large, plus licensing).
#    Each project README has the download link. Put the files in a
#    data/ folder inside that project. The notebooks use paths like
#    data/application.csv
```

## License

MIT License, see [LICENSE](./LICENSE). The datasets stay under the license of whoever published them.
