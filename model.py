import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# Load the trained Keras model
model = load_model('laptop_price_prediction_model.h5')

# Load the StandardScaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Load the X_train columns (for consistent feature order)
with open('X_train_columns.pkl', 'rb') as f:
    X_train_columns = pickle.load(f)

st.title('Laptop Price Predictor')
st.write('Enter laptop specifications to get an estimated price in Euros.')

# Input fields for numerical features
inches = st.slider('Screen Size (Inches)', 10.0, 18.0, 15.6, step=0.1)
ram = st.slider('RAM (GB)', 2, 64, 8, step=2)
weight = st.slider('Weight (kg)', 0.5, 5.0, 2.0, step=0.1)

# Example categorical inputs (you'll need to expand this based on your actual columns)
st.subheader('Categorical Features')

company = st.selectbox('Company', ['Apple', 'HP', 'Acer', 'Asus', 'Dell', 'Lenovo', 'MSI', 'Microsoft', 'Xiaomi', 'Other'])
type_name = st.selectbox('Type Name', ['Notebook', 'Gaming', 'Ultrabook', '2 in 1 Convertible', 'Workstation', 'Other/Hybrid'])
opsys = st.selectbox('Operating System', ['Windows', 'macOS', 'Linux', 'Android', 'No OS', 'Other'])

# For simplicity, we'll create a dummy DataFrame matching the structure of X_train
# In a real app, you'd handle all ~337 columns. This is just a basic example.

# Create a dictionary to hold all feature values, initialized to 0
input_data = {col: 0 for col in X_train_columns}

# Fill in numerical features
input_data['Inches'] = inches
input_data['Ram'] = ram
input_data['Weight'] = weight

# Handle categorical features (one-hot encoding)
# Ensure column names match the X_train_columns exactly (e.g., 'Company_HP' not 'HP')

# Company
if f'Company_{company}' in input_data:
    input_data[f'Company_{company}'] = 1
elif company == 'Apple': # Apple is often the base for drop_first=True
    pass # No column for 'Company_Apple' if 'Apple' was the dropped first category
else: # Handle 'Other' or companies not directly in X_train_columns
    pass # For simplicity, not mapping to a specific 'Other' column here

# TypeName
if f'TypeName_{type_name}' in input_data:
    input_data[f'TypeName_{type_name}'] = 1
elif type_name == 'Notebook': # Assuming 'Notebook' was the dropped first category
    pass

# OpSys
if f'OpSys_{opsys}' in input_data:
    input_data[f'OpSys_{opsys}'] = 1
elif opsys == 'Windows': # Assuming 'Windows' was the dropped first category
    pass

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

# Scale numerical features
# Note: This requires the scaler to be fitted on the *original* numerical columns
# and then applied to the new input_df's numerical columns.
# Ensure the numerical columns are in the same order as when the scaler was fitted.

# Extract numerical columns from the input_df based on the numerical_features list used during training
numerical_features_list = ['Inches', 'Ram', 'Weight'] # This list should match the original one
input_df[numerical_features_list] = scaler.transform(input_df[numerical_features_list])

# Prediction
if st.button('Predict Price'):
    try:
        prediction = model.predict(input_df)[0][0]
        st.success(f'Predicted Laptop Price: €{prediction:.2f}')
    except Exception as e:
        st.error(f'Error during prediction: {e}')
        st.write("Please ensure all required features are correctly provided.")
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
from tensorflow.keras.models import load_model

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide"
)

# -----------------------------
# File Paths
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "laptop_price_prediction_model.h5"
SCALER_PATH = BASE_DIR / "scaler.pkl"
COLUMNS_PATH = BASE_DIR / "X_train_columns.pkl"

# -----------------------------
# Load Artifacts
# -----------------------------
@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH)

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    with open(COLUMNS_PATH, "rb") as f:
        x_train_columns = pickle.load(f)

    return model, scaler, x_train_columns


# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
    .main-title {
        font-size: 40px;
        font-weight: 800;
        color: #1f2937;
        margin-bottom: 5px;
    }
    .sub-text {
        font-size: 17px;
        color: #4b5563;
        margin-bottom: 25px;
    }
    .result-card {
        background: linear-gradient(135deg, #0f172a, #1e3a8a);
        padding: 28px;
        border-radius: 20px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 24px rgba(0,0,0,0.18);
        margin-top: 18px;
    }
    .price-text {
        font-size: 48px;
        font-weight: 800;
        margin-top: 8px;
        margin-bottom: 8px;
    }
    .info-box {
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 14px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">💻 Laptop Price Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-text">Enter laptop specifications and estimate the expected laptop price in Euros using your trained ANN model.</div>',
    unsafe_allow_html=True
)

# -----------------------------
# Load Model Files
# -----------------------------
try:
    model, scaler, X_train_columns = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Required file not found: {e}")
    st.info("Please keep these files in the same folder:\n- laptop_price_prediction_model.h5\n- scaler.pkl\n- X_train_columns.pkl")
    st.stop()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("Project Info")
    st.write("**Model:** Artificial Neural Network (ANN)")
    st.write("**Prediction Target:** Laptop Price in Euros")
    st.write("**Artifacts Used:**")
    st.write("- laptop_price_prediction_model.h5")
    st.write("- scaler.pkl")
    st.write("- X_train_columns.pkl")
    st.caption("This UI uses your saved trained ANN model for prediction.")

# -----------------------------
# Input Layout
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Basic Specifications")
    inches = st.slider("Screen Size (Inches)", 10.0, 18.0, 15.6, step=0.1)
    ram = st.slider("RAM (GB)", 2, 64, 8, step=2)
    weight = st.slider("Weight (kg)", 0.5, 5.0, 2.0, step=0.1)

with col2:
    st.subheader("Laptop Category")
    company = st.selectbox(
        "Company",
        ['Apple', 'HP', 'Acer', 'Asus', 'Dell', 'Lenovo', 'MSI', 'Microsoft', 'Xiaomi', 'Other']
    )
    type_name = st.selectbox(
        "Type Name",
        ['Notebook', 'Gaming', 'Ultrabook', '2 in 1 Convertible', 'Workstation', 'Other/Hybrid']
    )
    opsys = st.selectbox(
        "Operating System",
        ['Windows', 'macOS', 'Linux', 'Android', 'No OS', 'Other']
    )

# -----------------------------
# Create Input Data
# -----------------------------
input_data = {col: 0 for col in X_train_columns}

# Numerical inputs
if 'Inches' in input_data:
    input_data['Inches'] = inches
if 'Ram' in input_data:
    input_data['Ram'] = ram
if 'Weight' in input_data:
    input_data['Weight'] = weight

# One-hot encoded categorical features
company_col = f"Company_{company}"
type_col = f"TypeName_{type_name}"
opsys_col = f"OpSys_{opsys}"

if company_col in input_data:
    input_data[company_col] = 1

if type_col in input_data:
    input_data[type_col] = 1

if opsys_col in input_data:
    input_data[opsys_col] = 1

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

# -----------------------------
# Scale Numerical Columns
# -----------------------------
numerical_features_list = ['Inches', 'Ram', 'Weight']

try:
    input_df[numerical_features_list] = scaler.transform(input_df[numerical_features_list])
except Exception as e:
    st.error(f"Scaling error: {e}")
    st.stop()

# -----------------------------
# Show Input Summary
# -----------------------------
with st.expander("See selected input summary"):
    summary_df = pd.DataFrame([{
        "Screen Size (Inches)": inches,
        "RAM (GB)": ram,
        "Weight (kg)": weight,
        "Company": company,
        "Type Name": type_name,
        "Operating System": opsys
    }])
    st.dataframe(summary_df, use_container_width=True)

# -----------------------------
# Prediction
# -----------------------------
predict_btn = st.button("Predict Laptop Price", use_container_width=True)

if predict_btn:
    try:
        prediction = model.predict(input_df, verbose=0)[0][0]
        prediction = float(prediction)

        st.markdown(
            f"""
            <div class="result-card">
                <div style="font-size:18px;">Estimated Laptop Price</div>
                <div class="price-text">€ {prediction:.2f}</div>
                <div style="font-size:18px;">Predicted using ANN model</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                '<div class="info-box"><b>Model Used</b><br>Artificial Neural Network trained for laptop price prediction.</div>',
                unsafe_allow_html=True
            )
        with c2:
            st.markdown(
                '<div class="info-box"><b>Note</b><br>Prediction quality depends on how well the training data represents real laptop market patterns.</div>',
                unsafe_allow_html=True
            )

    except Exception as e:
        st.error(f"Error during prediction: {e}")
        st.write("Please ensure all required features are correctly provided and match training format.")

# -----------------------------
# Footer
# -----------------------------
st.write("---")
st.caption("Built with Streamlit and TensorFlow ANN model.")