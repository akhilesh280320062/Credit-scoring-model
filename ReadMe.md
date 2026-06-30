# Credit Scoring Model - CodeAlpha Internship

##  Project Overview
This repository contains the source code for **Task 1: Credit Scoring Model**, completed as part of the Machine Learning Internship at CodeAlpha. The objective of this project is to build a predictive model that evaluates an individual's creditworthiness based on their historical financial data.

## Objective
To predict whether a person has "Good Credit" (1) or "Bad Credit" (0) using classification algorithms. The project heavily emphasizes feature engineering and model evaluation using a comprehensive suite of performance metrics.

##Technical Approach
* **Data:** A synthetic dataset was generated simulating real-world financial attributes (income, debt-to-income ratio, credit utilization, payment history, etc.).
* **Feature Engineering:** Created derived metrics such as `debt_to_income_ratio` and a `financial_health_index` to improve model accuracy.
* **Models Implemented:** * Logistic Regression
  * Decision Tree Classifier
  * Random Forest Classifier

##  Evaluation Metrics
The models were evaluated and compared using the following metrics:
* Accuracy
* Precision
* Recall (Sensitivity)
* F1-Score
* ROC-AUC Score

*A visualization comparing the ROC curves of all three models is included in the repository outputs.*

## How to Run the Project
1. Clone this repository to your local machine.
2. Ensure you have the required libraries installed: `pip install pandas numpy scikit-learn matplotlib seaborn`
3. Run the Python script or execute the Jupyter Notebook cells. The script is self-contained and will automatically generate the synthetic dataset, train the models, and output the ROC curve visualization.
