Heart failure is a serious and growing global health concern, contributing to high morbidity and mortality rates. Early prediction of patient outcomes can significantly assist healthcare professionals in making informed decisions for treatment planning, risk stratification, and resource allocation.

This project leverages machine learning and data-driven approaches to predict the likelihood of death among heart failure patients based on clinical features.
A Streamlit web application is also developed for real-time prediction and interactive exploration of the results.

📊 Dataset

The dataset consists of clinical records of patients diagnosed with heart failure.
Each record includes key physiological and biochemical features such as:

Age

Ejection Fraction (percentage of blood leaving the heart each time it contracts)

Serum Creatinine (indicator of kidney function)

Serum Sodium

Platelets, Anaemia, Diabetes, High Blood Pressure, etc.

These features serve as input variables to predict whether a patient is likely to survive or not.

⚙️ Project Workflow
1️⃣ Data Preprocessing

Handling missing values

Encoding categorical variables

Normalizing and standardizing numerical features

2️⃣ Exploratory Data Analysis (EDA)

Visualizing distributions of key features

Correlation analysis to identify significant predictors

Kaplan-Meier survival curves for survival trend visualization

3️⃣ Modeling

Several machine learning models were trained and compared, including:

Logistic Regression

Random Forest Classifier

XGBoost Classifier

Support Vector Machine (SVM)

Neural Network (Keras Sequential Model)

4️⃣ Model Evaluation

Performance was assessed using:

Accuracy

Classical ML models → ~74–77%

Neural Network (Keras) → ~80–81% (Validation Accuracy ≈ 81%)

Confusion Matrix for performance visualization

Precision, Recall, and F1-score for detailed evaluation

💻 Deployment

A user-friendly Streamlit web app was developed to:

Allow users to input patient clinical data

Predict the likelihood of mortality

Display model insights and explanations interactively

You can access the deployed app here: (https://predicting-mortality-of-heart-failure-patients.streamlit.app/)

📈 Key Insights

Serum Creatinine and Ejection Fraction showed strong correlation with mortality.

Older age and comorbidities (like diabetes and high blood pressure) increased risk levels.

Ensemble and deep learning models performed better than classical approaches.

🧠 Tech Stack

Python

Libraries: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost, Keras, Streamlit

Environment: Jupyter Notebook, Streamlit

🚀 Future Work

Incorporate more clinical variables (e.g., lifestyle factors, medication history)

Implement explainable AI techniques (like SHAP or LIME) for model interpretability

Enhance model performance with hyperparameter tuning and cross-validation

👩‍💻 Author

Shazia Afraz
