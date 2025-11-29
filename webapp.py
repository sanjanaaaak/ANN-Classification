import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle
import traceback

st.title('Customer Churn Prediction')

# ----------------------------
# Load model + encoders safely
# ----------------------------
try:
    model = tf.keras.models.load_model('model.h5')

    with open('label_encoder_gender.pkl', 'rb') as file:
        label_encoder_gender = pickle.load(file)

    with open('onehot_encoder_geo.pkl', 'rb') as file:
        onehot_encoder_geo = pickle.load(file)

    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)

except Exception as e:
    st.error("Error loading model or encoders.")
    st.code(traceback.format_exc())
    st.stop()


# ----------------------------
# User Inputs
# ----------------------------
geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])


# ----------------------------
# Prepare Input Data
# ----------------------------
try:
    # Encode Gender
    gender_encoded = label_encoder_gender.transform([gender])[0]

    input_data = pd.DataFrame({
        'CreditScore': [credit_score],
        'Gender': [gender_encoded],
        'Age': [age],
        'Tenure': [tenure],
        'Balance': [balance],
        'NumOfProducts': [num_of_products],
        'HasCrCard': [has_cr_card],
        'IsActiveMember': [is_active_member],
        'EstimatedSalary': [estimated_salary]
    })

    # One-hot encode Geography
    geo_encoded = onehot_encoder_geo.transform([[geography]])

    # Convert to dense if sparse
    if hasattr(geo_encoded, "toarray"):
        geo_encoded = geo_encoded.toarray()

    # Handle sklearn version differences
    try:
        geo_columns = onehot_encoder_geo.get_feature_names_out(['Geography'])
    except:
        geo_columns = onehot_encoder_geo.get_feature_names(['Geography'])

    geo_df = pd.DataFrame(geo_encoded, columns=geo_columns)

    # Combine both
    input_data = pd.concat([input_data.reset_index(drop=True), geo_df], axis=1)

except Exception as e:
    st.error("Error in encoding input data.")
    st.code(traceback.format_exc())
    st.stop()


# ----------------------------
# Scaling + Prediction
# ----------------------------
try:
    input_scaled = scaler.transform(input_data)

    pred = model.predict(input_scaled)
    pred_proba = pred[0][0]

    st.write(f"### Churn Probability: **{pred_proba:.2f}**")

    if pred_proba > 0.5:
        st.error("The customer is **likely to churn**.")
    else:
        st.success("The customer is **not likely to churn**.")

except Exception as e:
    st.error("Error during scaling or prediction.")
    st.code(traceback.format_exc())
