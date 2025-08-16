import pandas as pd
import numpy as np

data=pd.read_csv("data/Churn_data.csv")
df=pd.DataFrame(data)
#print(df)
nulls=df.isnull().sum()
#print(nulls)#no nulls found
print(df.shape)
df.drop_duplicates(inplace=True)
print(df.shape)
numcol=['customer_id','credit_score','age','tenure','balance','products_number','credit_card','active_member','estimated_salary','churn']

for cols in numcol:
    if (df[cols]<0).any():
        print("Negative found")#there are no negatives but just in case
        df[cols]=df[cols].apply(lambda x:max(0,x))
print(df)
df.to_csv('data/Churn_data_cleaned.csv',index=False)
