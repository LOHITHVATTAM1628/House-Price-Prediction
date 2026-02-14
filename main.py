from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# -------------------------
# Create FastAPI app
# -------------------------
app = FastAPI(title="House Price Prediction API",
    description="ML Model API to predict California house prices",
    version="1.0.0")

# -------------------------
# Train Model (runs once at startup)
# -------------------------
housing = fetch_california_housing()
dataset = pd.DataFrame(housing.data, columns=housing.feature_names)
dataset["price"] = housing.target

X = dataset.iloc[:, :-1]
Y = dataset.iloc[:, -1]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LinearRegression()
model.fit(X_train_scaled, Y_train)

# -------------------------
# Input Data Model
# -------------------------
class HouseInput(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

# -------------------------
# Root Endpoint
# -------------------------
@app.get("/")
def home():
    return {"message": "House Price Prediction API is Running 🚀"}

# -------------------------
# Prediction Endpoint
# -------------------------
@app.post("/predict")
def predict(data: HouseInput):

    input_data = np.array([[ 
        data.MedInc,
        data.HouseAge,
        data.AveRooms,
        data.AveBedrms,
        data.Population,
        data.AveOccup,
        data.Latitude,
        data.Longitude
    ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    return {
        "predicted_price_in_100k": float(prediction[0])
    }
