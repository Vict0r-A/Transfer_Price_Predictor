# Player Market Value Prediction

## Description

This project builds a **supervised, machine learning regression predictive model** that attempts to accurately predict **market value of professional football players** based on their performance metrics and positional information via **XGBoost**. It is deployed as a Streamlit app and hosted on IONOS to showcase the predictive model in action.


[Live Demo](https://www.victoradams.co.uk/transfer_price_predictor)

 
 
---

## Dataset
 
The dataset is sourced from [Kaggle](https://www.kaggle.com/datasets/khanghunhnguyntrng/football-players-transfer-fee-prediction-dataset), which contains historical performance statistics of football players across the world in the 2021/22 and 2022/23 season.


---
## App in Action
<img width="1440" height="900" alt="Screenshot 2025-10-30 at 16 41 37" src="https://github.com/user-attachments/assets/d83c1abb-f620-44f6-bbaf-b4a68853e81a" />




 

## Technologies Used

- **Python**  
# Libraries used
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **XGBoost**  
- **Matplotlib**
- **Seaborn**  
- **Streamlit** 
- **Joblib** 

---

## Model Evaluation


| **Metric** | **Training Set** | **Test Set** |
|-------------|------------------|---------------|
| **Pre-tuning MSE** | 4.23 × 10¹² | 6.80 × 10¹² |
| **Pre-tuning RMSE** | €2.06 M | €2.61 M |
| **Pre-tuning R²** | 0.9477 | 0.9248 |
| **Post-tuning MSE** | — | 6.45 × 10¹² |
| **Post-tuning RMSE** | — | €2.54 M |
| **Post-tuning R²** | 0.9777 | 0.9286 |


The tuned model explains approximately **93% of the variance** in transfer price (**current_value**) and achieved an (RMSE) average prediction error of about **€2.5 million**.
The hyperparameter tuning was performed using **RandomizedSearchCV** with 5-fold cross-validation.
 


---

## How to Run Locally


 
# Create an environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

- Install Dependencies
pip install -r requirements.txt

- Place Model Information in Project Root Folder
xgb_tuned_model.pkl (the model)
feature_names.pkl  (the feature names and order)
 

- Run the App
streamlit run app.py
