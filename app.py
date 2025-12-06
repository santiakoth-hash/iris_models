import streamlit as st
import pandas as pd
import joblib
import numpy as np

# loading the model
model=joblib.load('model.pkl')

st.title('Iris Species Prediction')
st.write('Please enter features of the iris flower to predict its species')

sepal_lenghth=st.number_input('sepal lenghth(cm)',min_value=0.0,max_value=10.0,step=0.1)
sepal_width=st.slider('sepal width(cm)',0,10,4)
petal_lenghth=st.slider('petal Length(cm)',0,10,2)
petal_width=st.slider('petal width(cm)',0,10,6)

if st.button('predict'):
    input_features=np.array([[sepal_lenghth,sepal_width,petal_lenghth,petal_width]])

    #make preduiction
    prediction=model.predict(input_features)

    species={0:'setosa',1:'versicolor',2:'virginita'}
    predicted_species=species[prediction[0]]

    #displating output
    st.success(f'The predicted species is:{predicted_species}')
