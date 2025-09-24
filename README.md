# House Price Prediction using Advanced Regression Techniques

End-to-end machine learning on the Ames, Iowa housing data (Kaggle *House Prices: Advanced Regression Techniques*): exploratory analysis, preprocessing, five-method feature selection and a comparison of linear, regularised, bagging and boosting models.

**Period:** July - September 2025 · **Stack:** Python, pandas, NumPy, scikit-learn, XGBoost, seaborn / matplotlib

## At a glance
| | |
|---|---|
| Data | 1,460 training houses, 80 features, target `SalePrice` (USD) |
| Feature engineering | 80 raw features became **192 predictors** after encoding, then were cut to **21** |
| Best model | **XGBoost** on the 21 features: test RMSE **$28,206**, test R² **0.896** |
| Kaggle public score | **0.14696** (RMSE on log price, lower is better) |
| Key finding | Quality, size, age and location explain most of the price. A 21-feature model matches the 192-feature one. |

![SalePrice distribution](assets/saleprice-distribution.png)

## Project pipeline
| Stage | Notebook | Output |
|---|---|---|
| 1. Exploration | [01_exploratory_data_analysis](notebooks/01_exploratory_data_analysis.ipynb) | Distributions, outliers, skewness, correlations |
| 2. Preprocessing | [02_data_preprocessing](notebooks/02_data_preprocessing.ipynb) | Clean, encoded, transformed and scaled dataset (192 predictors) |
| 3. Feature selection and modelling | [03_feature_selection_and_modeling](notebooks/03_feature_selection_and_modeling.ipynb) | 21-feature subset, model comparison, tuning (`GridSearchCV`, `RandomizedSearchCV`), XGBoost and the Kaggle submission files |

---

## 1. Exploratory data analysis
- `SalePrice` ranges from **$34,900 to $755,000** (mean $180,921, std $79,443) and is **right-skewed** (skewness 1.88): most homes sit between $100k and $200k, with a long expensive tail.
- Price rises steadily with **overall quality**, and the spread widens at the top end.
- Living area (`GrLivArea`) has a strong, almost linear relationship with log price. A few very large houses (over about 4,500 sq ft) sell for much less than the trend and are clear outliers.
- Strongest correlations with price: `OverallQual`, `GrLivArea`, `GarageCars`, `GarageArea`, `TotalBsmtSF`, `1stFlrSF`.
- Categorical features are uneven: a few classes dominate (for example vinyl siding), and `Neighborhood` (25 levels) and zoning have a strong effect on price.

| Price by overall quality | Living area vs log price |
|---|---|
| ![Price by quality](assets/eda-saleprice-by-overall-quality.png) | ![GrLivArea vs log price](assets/eda-grlivarea-vs-logprice.png) |

## 2. Data preprocessing
Train and test were combined (2,919 rows) so encoding and scaling stay consistent, with the target kept only on the training rows and an `_origin` flag used to split them again, which avoids data leakage.

**Missing values**

| Group | Examples | Treatment |
|---|---|---|
| Almost empty (> 80% missing) | `PoolQC` 99.7%, `MiscFeature` 96.4%, `Alley` 93.2%, `Fence` 80.4% | Dropped |
| Structural absence | no basement, garage, fireplace | Categorical set to `"None"`, numeric set to 0 (decided from evidence such as `TotalBsmtSF == 0`) |
| `LotFrontage` (16.7%) | | Median **per neighbourhood**, since frontage depends on local lot geometry |
| Remaining gaps | | Median for numeric, mode for categorical |

| Before imputation | After imputation |
|---|---|
| ![Missing before](assets/preprocessing-missing-values-before.png) | ![Missing after](assets/preprocessing-missing-values-after.png) |

**Encoding**
- **Ordinal** features (`ExterQual`, `KitchenQual`, `BsmtQual`, ...) mapped with explicit rankings (Poor < Fair < Typical < Good < Excellent).
- **Nominal** features (`Neighborhood`, `MSZoning`, `HouseStyle`, `Exterior1st`, ...) one-hot encoded.
- **Rare categories** (fewer than 15 rows or under 0.5% of the data) collapsed into `Other` to avoid sparse, noisy dummy columns.

**Transformation and scaling**
- `log1p` on `SalePrice` (skewness 1.88), `LotArea` (12.20) and `GrLivArea` (1.37).
- `StandardScaler` for normal-like features and `RobustScaler` for outlier-heavy ones.

| `SalePrice` before and after log1p | `LotArea` and `GrLivArea` before and after log1p |
|---|---|
| ![SalePrice log](assets/preprocessing-saleprice-log-transform.png) | ![LotArea GrLivArea log](assets/preprocessing-lotarea-grlivarea-log.png) |

## 3. Feature selection (192 -> 21)
Five independent methods were applied and cross-checked, so a feature survives only if several signals support it.

| Method | Type | What it did |
|---|---|---|
| Correlation thresholding | Filter | Dropped features with \|r\| < 0.05 against the target, and kept the stronger of highly correlated pairs (kept `GarageCars`, dropped `GarageArea`) |
| Mutual information | Filter | Ranked linear and non-linear dependence on `SalePrice` |
| Random Forest importance | Embedded | Dropped predictors with importance below 0.005 |
| RFECV | Wrapper | Cross-validated error plateaus at roughly 50 features |
| Lasso (L1) | Embedded | Shrank weak coefficients to exactly zero |

| Mutual information | Random Forest importance |
|---|---|
| ![MI](assets/mutual-information.png) | ![RF](assets/random-forest-importance.png) |

| RFECV curve | Lasso coefficients |
|---|---|
| ![RFECV](assets/rfecv-feature-count.png) | ![Lasso](assets/feature-selection-lasso-coefficients.png) |

**Final subset (21 features, about 11% of the original):** `OverallQual`, `GrLivArea`, `YearBuilt`, `TotalBsmtSF`, `GarageCars`, `1stFlrSF` and others, plus key neighbourhood dummies, `SaleType_New` and `Condition1_Norm`. They capture the main price drivers: quality, size, age and location.

## 4. Modelling and evaluation
Models: Linear Regression (baseline), Ridge, Lasso, Random Forest, XGBoost. Metrics: RMSE (in dollars) and R². Validation: 80/20 train-test split plus 5-fold cross-validation, with the full 192-feature set compared against the reduced 21-feature set.

**Does feature reduction hurt? No.**

| Model | Features | Train RMSE | Train R² | Test RMSE | Test R² |
|---|---|---|---|---|---|
| Linear Regression | 192 (full) | 25,845 | 0.888 | 33,587 | 0.853 |
| Linear Regression | 21 (reduced) | 32,252 | 0.826 | 33,361 | 0.855 |
| Ridge | 192 (full) | 25,847 | 0.888 | 33,568 | 0.853 |
| Ridge | 21 (reduced) | 32,252 | 0.826 | 33,365 | 0.855 |
| Random Forest | 192 (full) | 10,945 | 0.980 | 28,297 | 0.896 |
| Random Forest | 21 (reduced) | 11,674 | 0.977 | 27,905 | 0.898 |

Training error rises slightly with fewer features, but test error stays level or improves, meaning the smaller models generalise at least as well.

**Final comparison on the 21 features** (test set):

| Model | Test RMSE | Test R² | Note |
|---|---|---|---|
| **XGBoost (default)** | **28,206** | **0.896** | Best overall |
| Lasso (grid search, alpha 0.003) | 28,336 | 0.895 | Stable after tuning |
| Ridge (default) | 28,373 | 0.895 | Solid baseline |
| Random Forest (default) | 28,472 | 0.894 | Strong, slightly below XGBoost |
| Ridge (grid search, alpha 100) | 28,600 | 0.893 | Minor drop after tuning |
| Random Forest (tuned) | 29,413 | 0.887 | Over-tuning made it worse |
| XGBoost (tuned + early stopping) | 31,483 | 0.871 | Underfit from aggressive tuning |
| Lasso (default) | 88,271 | -0.016 | Very poor baseline |

![Test RMSE by model](assets/model-comparison-test-rmse.png)

Everything in this section is produced by [notebook 03](notebooks/03_feature_selection_and_modeling.ipynb). Ridge and Lasso were tuned with `GridSearchCV` (5-fold) and Random Forest and XGBoost with randomized search. XGBoost's tuned setup used learning rate 0.05, depth 4, subsample 0.9 and early stopping. **Tuning did not beat the defaults here**: the four best models sit within about $300 of each other, so the extra tuning gave no gain on this dataset.

**Best model, XGBoost (default, 21 features):** predictions hug the diagonal for the bulk of houses. The error grows for the most expensive homes, where there are few examples to learn from.

| Predicted vs actual | Residuals vs predicted |
|---|---|
| ![Predicted vs actual](assets/model-predicted-vs-actual.png) | ![Residuals](assets/model-residuals-vs-predicted.png) |

### Kaggle leaderboard
| Submission | Public score (lower is better) |
|---|---|
| XGBoost | **0.14696** |
| Random Forest | 0.15344 |
| Baseline | 0.15627 |

![Kaggle submissions](assets/kaggle-submissions.png)

## Challenges and solutions
| Challenge | Solution |
|---|---|
| Large amounts of missing data (`PoolQC`, `Alley`, `MiscFeature`) | Dropped near-empty columns, treated structural absence explicitly |
| Heavily skewed target and features | `log1p` transforms, then scaling suited to each distribution |
| Outliers in `GrLivArea`, `TotalBsmtSF`, `LotArea` | Detected with boxplots and the largest ones removed |
| Multicollinearity (`GarageCars` vs `GarageArea`) | Correlation filtering plus Ridge and Lasso regularisation |
| Rare categories | Collapsed into `Other` |

## Takeaways
- **Preprocessing and feature selection mattered as much as the choice of model.** Models trained on 21 well-chosen features matched the 192-feature versions.
- **Quality, size and location dominate price**: `OverallQual`, `GrLivArea`, `GarageCars` and neighbourhood.
- **More tuning is not always better**: the default XGBoost beat both tuned versions.

## Demo
[Watch the project walkthrough (Google Drive)](https://drive.google.com/file/d/1P0HY0I6Xl-g-CAw4aHb4JQHKpEU7cVR0/view?usp=sharing)

## Repository layout
```
notebooks/   Three notebooks: EDA, preprocessing, feature selection + modelling
assets/      Figures used in this README
report/      house-price-prediction-report.pdf (full write-up with all notebook output)
```

## Running it
The notebooks were developed in Google Colab.
1. Download `train.csv` and `test.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (not included in this repo).
2. Open the notebooks in Colab or Jupyter, point the data paths at those files and run them in order.
3. Notebook 03 reads the preprocessed dataset produced by the preprocessing stage, then runs the feature selection, model comparison, tuning and writes `submission*.csv` files for Kaggle.

```
pip install -r requirements.txt
```

## License
MIT
