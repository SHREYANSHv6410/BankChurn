import streamlit as st
import pandas as pd
import joblib as jb
model=jb.load("models/classification_model.pkl")
st.title("Bank Churn predictor")
st.write("Enter credit score,country (Germany or not), country (Spain or not), gender,age, tenure, balance, products number, credit card or not , active member or not and estimated salary")
score=st.number_input("credit score",min_value=0,value=600)
country_germany=st.number_input("Country(Germany)",min_value=0,max_value=1,value=1)
country_spain=st.number_input("Country(Spain)",min_value=0,max_value=1,value=1)
gender=st.number_input("Gender(male=1,female=0)",min_value=0,max_value=1,value=0)
age=st.number_input("Age",min_value=18,value=18)
tenure=st.number_input("Tenure",min_value=0,value=0)
balance = st.number_input("Balance",min_value=0.0,value=1000.0,step=0.01,format="%.2f")
prod_no=st.number_input("Product no",min_value=0,value=0)
credit_card=st.number_input("Credit card(Yes=1, No=0)",min_value=0,max_value=1,value=0)
active=st.number_input("Active member (Yes=1, No=0)",min_value=0,max_value=1,value=0)
salary=st.number_input("Estimated Salary",min_value=0.0,value=1000.0,step=0.01,format="%.2f")

input=pd.DataFrame([[score,country_germany,country_spain,gender,age,tenure,balance,prod_no,credit_card,active,salary]])
if st.button("Predict churn"):
    pred=model.predict(input)
    outp=''
    if(pred==[0]):
        outp='Will not churn'
    else:
        outp='Will churn'
    st.success(f"{outp}")
st.image("plots/age_churn_histogram.png")
st.image("plots/creditscore_churn_histogram.png")
st.image("plots/heatmap.png")
st.image("plots/salary_churn_histogram.png")