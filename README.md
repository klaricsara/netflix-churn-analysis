# Netflix Customer Churn Prediction and Behavioural Profiling

## Project Overview

This machine learning project investigates customer churn using the Netflix Customer Churn and Engagement Analytics dataset.

The project combines supervised and unsupervised learning to predict customer churn, identify distinct behavioural profiles among churned customers, and explore potential targeted retention strategies.

## Research Question

To what extent can customer engagement behaviour predict churn, and what distinct behavioural profiles can be identified among churned customers?

## Objectives

- Explore and understand customer characteristics and engagement behaviour.
- Identify data quality issues and apply appropriate preprocessing techniques.
- Develop and evaluate churn classification models.
- Assess the predictive contribution of engagement variables.
- Identify and evaluate behavioural clusters among churned customers.
- Integrate churn prediction and customer profiling.
- Propose potential targeted retention strategies.

## Dataset

https://www.kaggle.com/datasets/zeyadmohamed26/netflix-customer-churn-and-engagement-analytics/data

- 5,000 customer records
- 14 variables
- Target variable: `churned`
- Binary classification and customer segmentation

## Methodology

1. Business understanding and research question
2. Univariate and bivariate exploratory analysis
3. Multivariate analysis and preprocessing
4. Machine learning pipeline and evaluation
5. Interpretation, report and presentation

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook, GitHub and LaTeX Beamer.

## Installation

Install the required Python libraries by running the following command from the root of the repository:

```bash
python -m pip install -r requirements.txt
```

Open the notebooks using Jupyter Notebook or Visual Studio Code.

## Notebooks

| Notebook | Description |
|---|---|
| `01_exploratory_analysis.ipynb` | Data understanding, data quality assessment, univariate, bivariate and correlation analysis. |
| `02_preprocessing.ipynb` | Feature selection, train-test splitting, numerical standardisation and categorical encoding. |