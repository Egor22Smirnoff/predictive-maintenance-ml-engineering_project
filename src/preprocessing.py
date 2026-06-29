# src/preprocessing.py
import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess(df):
    X = df.drop(["Machine failure", "UDI", "Product ID"], axis=1)
    y = df["Machine failure"]
    
    X = pd.get_dummies(X, columns=["Type"])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y