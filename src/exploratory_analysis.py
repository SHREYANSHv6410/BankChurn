import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


data=pd.read_csv("data/Churn_data_cleaned.csv")
df=pd.DataFrame(data)
#print(df)
sns.set_style('whitegrid')
plt.figure(figsize=(10,6))
sns.histplot(x=df['age'],hue=df['churn'],bins=30,kde=True)
plt.xlabel("Age")
plt.ylabel("No of people")
plt.title("Age Churn histogram")
plt.savefig("plots/age_churn_histogram.png")
plt.show()#age 40 to 50 shows maximum churn values


plt.figure(figsize=(10,6))
sns.set_style("whitegrid")
sns.histplot(x=df['estimated_salary'],hue=df['churn'],bins=30,kde=True)
plt.xlabel("Salary")
plt.ylabel("No of people")
plt.title("Salary churn histogram")
plt.savefig("plots/salary_churn_histogram.png")
plt.show()


plt.figure(figsize=(10,6))
sns.set_style("whitegrid")
sns.histplot(x=df['credit_score'],hue=df['churn'],bins=30,kde=True)
plt.xlabel("Credit score")
plt.ylabel("No of people")
plt.title("Credit score churn histogram")
plt.savefig("plots/creditscore_churn_histogram.png")
plt.show()#600 to 700 shows maximum churn



corr_matrix=df.corr(numeric_only=True)
sns.heatmap(corr_matrix,annot=True,cmap='coolwarm',fmt='.2f')
plt.title("Heatmap")
plt.savefig("plots/heatmap.png")
plt.show()

