import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras import callbacks
import matplotlib.pyplot as plt
import seaborn as sns

# Load and preprocess data
@st.cache_resource
def load_data_and_model():
    df = pd.read_csv("heart_failure_clinical_records_dataset.csv")
    X = df.drop("DEATH_EVENT", axis=1)
    y = df["DEATH_EVENT"]

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Build ANN model
    model = Sequential()
    model.add(Dense(units=16, kernel_initializer='uniform', activation='relu', input_dim=12))
    model.add(Dense(units=8, kernel_initializer='uniform', activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(units=8, kernel_initializer='uniform', activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(units=1, kernel_initializer='uniform', activation='sigmoid'))

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Train on all data (for deployment, usually train on train, but here for simplicity)
    early_stopping = callbacks.EarlyStopping(min_delta=0.001, patience=20, restore_best_weights=True)
    model.fit(X_scaled, y, batch_size=25, epochs=100, callbacks=[early_stopping], verbose=0)

    return model, scaler, df

# Main app
def main():
    st.title("Heart Failure Mortality Prediction")
    st.write("Predict the risk of mortality for heart failure patients based on clinical data.")

    model, scaler, df = load_data_and_model()

    st.header("Patient Information")
    st.write("Enter the patient's clinical details:")

    # Inputs
    age = st.number_input("Age", min_value=0, max_value=120, value=None)
    anaemia = st.selectbox("Anaemia (0=No, 1=Yes)", ["Select", 0, 1], index=0)
    creatinine_phosphokinase = st.number_input("Creatinine Phosphokinase", min_value=0, value=None)
    diabetes = st.selectbox("Diabetes (0=No, 1=Yes)", ["Select", 0, 1], index=0)
    ejection_fraction = st.number_input("Ejection Fraction (%)", min_value=0, max_value=100, value=None)
    high_blood_pressure = st.selectbox("High Blood Pressure (0=No, 1=Yes)", ["Select", 0, 1], index=0)
    platelets = st.number_input("Platelets (kiloplatelets/mL)", min_value=0.0, value=None)
    serum_creatinine = st.number_input("Serum Creatinine (mg/dL)", min_value=0.0, value=None)
    serum_sodium = st.number_input("Serum Sodium (mEq/L)", min_value=0, value=None)
    sex = st.selectbox("Sex (0=Female, 1=Male)", ["Select", 0, 1], index=0)
    smoking = st.selectbox("Smoking (0=No, 1=Yes)", ["Select", 0, 1], index=0)
    time = st.number_input("Follow-up Time (days)", min_value=0, value=None)

    # Check if all inputs are provided
    if (age is None or anaemia == "Select" or creatinine_phosphokinase is None or diabetes == "Select" or
        ejection_fraction is None or high_blood_pressure == "Select" or platelets is None or
        serum_creatinine is None or serum_sodium is None or sex == "Select" or smoking == "Select" or time is None):
        st.warning("Please fill in all the fields to get a prediction.")
    else:
        # Collect inputs
        input_data = np.array([[age, anaemia, creatinine_phosphokinase, diabetes, ejection_fraction,
                                high_blood_pressure, platelets, serum_creatinine, serum_sodium, sex, smoking, time]])

        # Scale
        input_scaled = scaler.transform(input_data)

        # Predict
        prediction_prob = model.predict(input_scaled)[0][0]
        prediction = 1 if prediction_prob > 0.5 else 0

        st.header("Prediction")
        if prediction == 1:
            st.error(f"High risk of mortality. Probability: {prediction_prob:.2f}")
        else:
            st.success(f"Low risk of mortality. Probability: {prediction_prob:.2f}")

        st.write(f"Predicted Probability of Death: {prediction_prob:.2f}")

    # Optional: Show some EDA
    st.header("Dataset Overview")
    st.write("Sample of the dataset:")
    st.dataframe(df.head())

    st.write("Correlation Heatmap:")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap="Blues", ax=ax)
    st.pyplot(fig)

if __name__ == "__main__":
    main()
