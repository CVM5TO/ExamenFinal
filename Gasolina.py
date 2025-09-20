import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # Predicción de costo gasolina regular en México ''')
st.image("regular.jpg", caption="Precio de gasolina por litro.")

st.header('Fecha y estado')

def user_input_features():
  # Entrada
  month = st.number_input('Més (Enero = 1, Febrero = 2... Etc):',  min_value=1, max_value=12, value = 1, step = 1)
  year = st.number_input('Año:', min_value=2017, max_value=2030, value = 2024, step = 1)
  Estado_indexed = st.number_input('Estado (Ver la imagen de lista de estados):', min_value=0, max_value=31, value = 0, step = 1)

  st.image("Estados.png", caption="Lista de estados.")

  user_input_data = {'month': month,
                     'year': year,
                     'Estado_indexed': Estado_indexed}
  features = pd.DataFrame(user_input_data, index=[0])
  return features

# Get user input
input_df = user_input_features()

# Define the coefficients and intercept from the trained model
# These values are obtained from the previous Spark MLlib training
coef = np.array([-0.011770245805431758, 0.9918127543542908, 0.06942849048972709])
inter = -1984.313469341867

# Make prediction
# The prediction is calculated as: intercept + month*coef[0] + year*coef[1] + Estado_indexed*coef[2]
pred = inter + input_df['month'][0] * coef[0] + input_df['year'][0] * coef[1] + input_df['Estado_indexed'][0] * coef[2]


st.subheader('Cálculo de precio de gasolina')
st.write('La predicción del costo es:', pred)
