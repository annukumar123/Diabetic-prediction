import numpy as np
import pandas as pd
from requests import models
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import xgboost as xgb
import pickle

# Load the dataset
df = pd.read_csv(r'C:\Users\ANNU\OneDrive\Desktop\ML Basic Projects\PIMA_diabetes_dataset_synthv2.0.csv')

df=df.sample(n=4000,random_state=42)
df.shape

cols_with_zero=['BloodPressure','BMI','SkinThickness','Insulin']
df[cols_with_zero]=df[cols_with_zero].replace(0,np.nan)

df['Glucose']=df['Glucose'].fillna(df['Glucose'].mean())
df['BloodPressure']=df['BloodPressure'].fillna(df['BloodPressure'].mean())
df['SkinThickness']=df['SkinThickness'].fillna(df['SkinThickness'].mean())
df['Insulin']=df['Insulin'].fillna(df['Insulin'].mean())
df['BMI']=df['BMI'].fillna(df['BMI'].mean())


X=df.drop(columns='Outcome')
Y=df['Outcome']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=2,stratify=Y)

scaler=StandardScaler()
scaler.fit(X_train)
X_train=scaler.transform(X_train)
X_test=scaler.transform(X_test)

model=LogisticRegression()
model.fit(X_train,Y_train)

model1=RandomForestClassifier(n_estimators=100,random_state=42,max_depth=5)
model1.fit(X_train,Y_train)

model2=DecisionTreeClassifier(random_state=42,max_depth=5)
model2.fit(X_train,Y_train)

model3=XGBClassifier(n_estimators=100,random_state=42,max_depth=5,eval_metric='logloss',learning_rate=0.1,subsample=0.8,colsample_bytree=0.8)
model3.fit(X_train,Y_train)

models = {
    'Logistic Regression': model,
    'Random Forest': model1,
    'Decision Tree': model2,
    'XGBoost': model3
}


# Save the model to a file
with open('diabetes_model.pkl', 'wb') as file:
    pickle.dump(models, file)

with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)


print("Models and scalar saved to diabetes_model.pkl")