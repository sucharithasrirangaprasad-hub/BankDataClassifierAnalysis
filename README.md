# Bank Marketing Data: Modeling for Term Deposits

## 1. Business Problem
The goal of this project is to increase the efficiency of a Portuguese bank's telemarketing department. The dataset contains results from multiple marketing campaigns where phone calls were made to sell long-term deposits. 

Out of over 41,000 contacts, only about 11% resulted in a subscription. Randomly calling every customer is expensive. We need a machine learning model that predicts which customers are most likely to say "Yes," allowing the bank to prioritize high-value leads.

## 2. Data Cleaning & Standardizing
We dropped rows where 'marital' or 'job' is 'unknown' as the number of these rows is low. The rest of the rows with unknown values are retained treating “Unknown” as another possible value.
* **Encoding:** Categorical variables (job, marital status, education) were converted into numerical values using One-Hot Encoding and Label Encoding.
* **Target Mapping:** The outcome variable `y` was converted into a binary format (1 for 'yes', 0 for 'no').
* **Feature Selection:** We focused on the most relevant bank client data, dropping unnecessary columns to reduce noise.
* **Standardization:** We applied `StandardScaler` to ensure that features with large numerical ranges (like 'balance' or 'age') didn't unfairly dominate the model's decision-making.
* 
## 3. Baseline Modeling 
We initially trained four classifiers using their default settings to establish a performance floor:
* Logistic Regression
* K-Nearest Neighbors (KNN)
* Decision Trees
* Support Vector Machines (SVM)

**What we learned from Base Models:**
Because 89% of the customers said "No," the models learned to predict "No" for everyone. While this resulted in a high accuracy of ~88%, the models found low or **zero** actual subscribers. This made models sub optimal for the bank’s business objective.

## 4. Model Optimization
To fix the baseline issues, we used `GridSearchCV` to perform an exhaustive search for the best hyperparameters, focusing on the **F1 Score** rather than pure Accuracy. Key optimizations included:
* **Class Weighting:** We used `class_weight='balanced'` to force models to pay more attention to the minority "Yes" group.
* **Pruning:** We restricted Decision Tree depth to prevent overfitting.
* **Distance Weighting:** In KNN, we gave closer neighbors more influence.
* **Cross-Validation:** Each model was tested across 5 different folds of data.

## 5. Visualizations & Interpretations
The project utilized three primary visualization types
* **Distribution Plots:** Used during EDA to visualize the massive class imbalance between subscribers and non-subscribers.
* **Confusion Matrices:** These provided a "Scorecard" for each model. By comparing Problem 10 to Problem 11, we saw the True Positive count move from zero to hundreds, visually confirming that our tuning worked.
* **ROC Curves & AUC:** These graphs showed the trade-off between True Positive Rate and False Positive Rate. Our optimized models achieved an AUC of ~0.66, demonstrating a significant improvement over random guessing.


## 6. Final Results & Recommendations
The optimized **Decision Tree** and **Logistic Regression** models emerged as the most practical choices. 
While the total accuracy dropped slightly from the baseline, the **F1 Score** rose from 0 to **0.25**. 

* **Recommendation:** The bank should deploy the optimized Decision Tree model to rank customers. By calling only the "Top 20%" of customers identified by the model,
*  the bank can capture the majority of potential subscribers while cutting the number of wasted calls by more than half.

