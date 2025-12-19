import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression

# Training data
X = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]).reshape(-1, 1)
y = np.array([30000, 35000, 40000, 45000, 50000,
              55000, 60000, 65000, 70000, 75000])

# Model
model = LinearRegression()
model.fit(X, y)

# Streamlit UI
st.title("Salary Prediction App")

experience = st.slider("Years of Experience", 0, 20, 1)
if st.button("Predict"):
    salary = model.predict([[experience]])
    st.success(f"Predicted Salary: ₹ {int(salary[0])}")

