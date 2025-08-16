import pandas as pd
import joblib as jb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score

data=pd.read_csv("data/Churn_data_cleaned.csv")
df=pd.DataFrame(data)
categorical_cols=['country','gender']

df=pd.get_dummies(df,columns=categorical_cols,drop_first=True)

X=df[['credit_score','country_Germany', 'country_Spain', 'gender_Male','age','tenure','balance','products_number','credit_card','active_member','estimated_salary']]
Y=df['churn']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
X_train=X_train.reset_index(drop=True)
X_test=X_test.reset_index(drop=True)
Y_train=Y_train.reset_index(drop=True)
Y_test=Y_test.reset_index(drop=True)
#print(X_train.columns)
#print(X_train)
model=LogisticRegression(solver='liblinear')
model.fit(X_train,Y_train)
print("Model trained!")
Y_pred=model.predict(X_test)
#print(Y_pred)
#print(model.predict([[619, 1, 0, 0, 42, 2, 0.00, 1, 1, 1, 101348.88]]))

accuracy=accuracy_score(Y_test,Y_pred)
print(f"Accuracy of this model is {accuracy}")
jb.dump(model,"models/classification_model.pkl")
print("Model added")
