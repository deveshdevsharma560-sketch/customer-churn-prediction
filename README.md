# Customer Churn Prediction

Predicting which telecom customers are likely to leave, and finding out why.

## Problem
Keeping an existing customer is cheaper than finding a new one. This project finds the main reasons customers churn (EDA) and builds a model to predict who is at risk (ML).

## Dataset
IBM Telco Customer Churn sample dataset (Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
It is a sample dataset of a fictional telecom company with 7,043 customers and 21 columns
(contract, tenure, services, charges, payment method and churn).
After cleaning, 7,032 rows were used.

## Steps
1. Cleaned the data: converted `TotalCharges` to numeric, dropped 11 rows with missing values and dropped `customerID`
2. Exploratory data analysis: churn rate and churn by contract, tenure, monthly charges and internet service
3. Prepared data: one-hot encoding and an 80/20 stratified train-test split
4. Trained Logistic Regression and Random Forest
5. Improved recall using `class_weight="balanced"`
6. Studied the model coefficients to see which features affect churn

## Key insights from EDA
- About 27% of customers churned, so the data is imbalanced
- Fiber optic customers churn the most (about 42%), compared with DSL (about 19%) and no internet (about 7%)
- Month-to-month contracts have the highest churn; one- and two-year contracts reduce churn risk
- Customers with shorter tenure and higher monthly charges churn more

## Model results
| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|---|
| Logistic Regression | 0.81 | 0.65 | 0.58 | 0.61 |
| Logistic Regression (balanced) | 0.73 | 0.49 | 0.80 | 0.61 |
| Random Forest | 0.79 | 0.63 | 0.52 | 0.57 |

The balanced Logistic Regression catches about 80% of customers who actually leave (up from 58%), but about half of the customers it flags will not churn. This trade-off suits a case where a low-cost retention offer is cheaper than losing a customer.

## Business recommendations
1. Offer discounts to move customers from month-to-month to longer contracts
2. Focus on new customers with onboarding offers and early check-ins
3. Review fiber optic plans for price or service-quality issues
4. Promote online security and tech support, which are linked to lower churn
5. Use the model to target low-cost retention offers

## Limitations
- The dataset is a fictional sample dataset, not real company data
- Coefficients show association, not proof of cause
- Results come from a single train-test split

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook