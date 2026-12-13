# Netflix Customer Churn: Prediction and Behavioural Profiles

Group project for the **Python for AI** course (Master 1), supervised by Nicolas Labroche.

**Authors:** Sara Klaric, Amine Terbouche, Arthur Lebolloch

## Research question

> To what extent does usage behaviour (engagement) predict customer churn, and what distinct profiles can be identified among churned customers?

Churn means a customer cancelling their subscription. For a streaming platform, keeping a subscriber is usually cheaper than finding a new one, so being able to spot the customers who are about to leave, and to understand what kind of customers they are, is useful to act before they cancel.

The project combines two types of machine learning:
- **supervised classification**: predict whether a customer will churn, and measure what engagement variables add;
- **unsupervised clustering**: group the churned customers into behavioural profiles, then assign the customers predicted as "at risk" to these profiles.

## Dataset

[Netflix Customer Churn and Engagement Analytics](https://www.kaggle.com/datasets/zeyadmohamed26/netflix-customer-churn-and-engagement-analytics) (Kaggle), stored in `data/raw/netflix_customer_churn.csv`.

- 5,000 customers, 14 variables, no missing values, no duplicates
- Target: `churned` (1 = left, 0 = stayed), balanced (50.3% churners)
- Variable groups: demographics (`age`, `gender`, `region`), account (`subscription_type`, `monthly_fee`, `payment_method`, `number_of_profiles`), context (`device`, `favorite_genre`), engagement (`watch_hours`, `last_login_days`, `avg_watch_time_per_day`)

## Repository structure

```
netflix-churn-analysis/
├── data/
│   ├── raw/netflix_customer_churn.csv   # original dataset
│   └── split_indices.csv                # shared train/test split (created by notebook 02)
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_classification.ipynb
│   └── 04_clustering.ipynb
├── results/
│   ├── figures/                         # figures used in the report and the slides
│   ├── cv_results.csv
│   ├── test_results.csv
│   ├── feature_importance.csv
│   ├── churn_predictions.csv
│   └── test_profiles.csv
├── requirements.txt
├── netflix-report.pdf                 # final project report
├── netflix-slides.pdf                 # final project presentation
└── README.md
```

## Project Deliverables

- [Final Report (PDF)](netflix-report.pdf)
- [Final Presentation (PDF)](netflix-slides.pdf)
  
## Notebooks

The notebooks must be run **in order**, because each one uses files created by the previous ones.

| Notebook | What it does | Main outputs |
|---|---|---|
| `01_exploratory_analysis` | Data quality checks, univariate, bivariate and correlation analysis. Finds two redundant variables: `monthly_fee` (fully determined by the plan) and `avg_watch_time_per_day` (equal to `watch_hours / (last_login_days + 1)`, which creates impossible values up to 98 h/day). | Preprocessing recommendations |
| `02_preprocessing` | Feature selection, stratified 80/20 train/test split, standardisation and one-hot encoding in a `ColumnTransformer`. | `data/split_indices.csv` |
| `03_classification` | Compares a feature set **A** (demographics, account, context) with a set **B** (A + engagement) using 4 models (dummy baseline, logistic regression, random forest, gradient boosting) and 5-fold cross-validation. Then tuning, threshold check, final test evaluation and permutation importance. | `cv_results.csv`, `test_results.csv`, `feature_importance.csv`, `churn_predictions.csv` |
| `04_clustering` | K-Means on the training churners (engagement variables), choice of k, comparison with Ward hierarchical clustering, stability analysis, profile description, and assignment of the at-risk test customers to the profiles. | `test_profiles.csv`, clustering figures |

## Main results

**Classification (notebook 03)**

| | ROC-AUC (5-fold CV) |
|---|---|
| Set A, best model | 0.638 (logistic regression) |
| Set B, logistic regression | 0.962 |
| Set B, random forest | 0.996 |
| Set B, gradient boosting | 0.998 |

- Engagement adds **+0.32 to +0.38** of ROC-AUC, in 5 folds out of 5.
- Final model: **gradient boosting** on set B, threshold 0.5. On the 1,000 test customers: ROC-AUC **1.000**, F1 **0.993**, accuracy **0.993** (7 errors: 4 false positives, 3 false negatives). Same model on set A: ROC-AUC 0.613.
- Most important variables (permutation importance on the test set): `watch_hours` (0.27) and `last_login_days` (0.19), far ahead of `number_of_profiles`, `subscription_type` and `payment_method`. Age, gender, region, device and favourite genre have no effect.

**Clustering (notebook 04)**

| Profile | Share of churners | Watch time (median) | Last login (median) |
|---|---|---|---|
| 0 · Heavy viewers who became inactive | 41% | 10.5 h | 45 days |
| 1 · Active but low-engagement | 28% | 2.1 h | 21 days |
| 2 · Disengaged | 31% | 2.2 h | 47 days |
| *Retained customers (for comparison)* | – | 13.7 h | 19 days |

- k = 3 chosen with the silhouette (0.424), the inertia elbow, Davies-Bouldin and stability (mean ARI 0.981 over 50 subsamples). `number_of_profiles` was removed from the clustering because it split the clusters artificially.
- Profile 1 is the most robust (also found by Ward). The split between profiles 0 and 2 is reproducible but cuts a continuum.
- The 504 at-risk test customers get a profile; the profiles generalise to the test churners (39% / 29% / 32%), and all 3 churners missed by the classifier belong to profile 0.

## Limitations

- The dataset is **probably synthetic**: the churn rate jumps sharply after 30 days without login and several variables have no effect at all, which suggests churn was generated by a simple rule. The method is valid, but these near-perfect scores would not hold on real customers.
- There are **no dates**, so we cannot check that the variables are measured before the customer leaves.
- All results are **associations, not causes**. The retention actions suggested by the profiles are hypotheses to test.

## Reproducibility

All random steps use `random_state=42`, and the train/test split is shared by all notebooks through `data/split_indices.csv`. Running the notebooks in order gives the results above.

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/
```

Then run `01` → `02` → `03` → `04` (in each notebook: *Run All*). The results were obtained with scikit-learn 1.9; small differences in the last decimal can appear with other versions.

## Use of generative AI

The group used a generative AI assistant (Claude, Anthropic) during the project, mainly to get help on the most technical parts of the code and the analysis, ask for suggestions, discuss methodological choices, explain concepts we did not fully understand, and help structure and write the report and the presentation. All results come from these notebooks, which we ran ourselves.
