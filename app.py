import streamlit as st 
from helper import predict
from tensorflow import keras

st.title('Face Mask Detector')

image_input = st.file_uploader('Please Upload a photo: ')

if image_input is not None:
    st.image(image_input, width=250)
    if st.button('Predict'):
        output = predict(image_input)
        if output==1:
            st.header('The Person Wore a Mask')
        else:
            st.header("No Mask has been Wore")