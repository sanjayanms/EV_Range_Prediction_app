import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import kagglehub
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib


path = kagglehub.dataset_download("urvishahir/electric-vehicle-specifications-dataset-2025")

print("Path to dataset files:", path)
file_path = os.path.join(path, "electric_vehicles_spec_2025.csv.csv")
data=pd.read_csv(file_path)

#os.chdir(".")

col_drop=["number_of_cells","battery_type","fast_charge_port","source_url","model","brand"]
data=data.drop(col_drop,axis=1)
data["cargo_volume_l"] = pd.to_numeric(data["cargo_volume_l"], errors="coerce")

target="range_km"
y=data[target]
X=data.drop([target],axis=1)

#Separate columns wrt data types

numerical_col=X.select_dtypes(include=["int64","float64"]).columns
categorial_col=X.select_dtypes(include=["object"]).columns

#Numeric Preprocessing
numeric_pipeline=Pipeline(steps=[("imputer",SimpleImputer(strategy="median")),("scalar",StandardScaler())])

#Categorical preprocessing
categorial_pipeline=Pipeline(steps=[("imputer",SimpleImputer(strategy="most_frequent")),("one_hot",OneHotEncoder())])

preprocessor= ColumnTransformer(transformers=[("numerical",numeric_pipeline,numerical_col),("categorical",categorial_pipeline,categorial_col)])

feature_selector=SelectFromModel(RandomForestRegressor(n_estimators=100),threshold="median")


pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("feature_selection", feature_selector),
    ("model", RandomForestRegressor(n_estimators=200, random_state=42))
])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train,y_train)

os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/model.pkl")
