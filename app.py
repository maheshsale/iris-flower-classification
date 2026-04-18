import streamlit as st
import pickle
import numpy as np
from sklearn.datasets import load_iris

with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

iris = load_iris()
target_names = iris.target_names 
print(target_names)   

st.title('Iris Flower Classification App')

st.write('Enter the flower measurements:')

sepal_length = st.slider('Sepal Length', 4.0, 8.0, 5.1)
sepal_width = st.slider('Sepal Width', 2.0, 4.5, 3.5)
petal_length = st.slider('Petal Length', 1.0, 7.0, 1.4)
petal_width = st.slider('Petal Width', 0.1, 2.5, 0.2)

if st.button('Predict'):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)
    predicted_class = target_names[prediction[0]]
    st.success(f'Predicted Flower: {predicted_class}')
