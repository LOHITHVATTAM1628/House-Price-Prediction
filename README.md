# 🏠 House Price Prediction API

A production-ready Machine Learning REST API built using **FastAPI** and **Scikit-learn** to predict California house prices.

---

## 📌 Project Description

This project trains a Linear Regression model using the California Housing dataset and exposes it through a FastAPI REST API.

Users can send house feature values as JSON input and receive the predicted house price in response.

This project demonstrates:
- Data preprocessing
- Feature scaling
- Model training
- Model evaluation
- REST API development
- API documentation using Swagger UI

---

## 🚀 Features

✔ Data loading from Scikit-learn dataset  
✔ Data preprocessing & scaling  
✔ Linear Regression model training  
✔ Model evaluation metrics  
✔ REST API using FastAPI  
✔ Interactive API documentation  
✔ JSON-based prediction endpoint  

---

## 🧠 Technologies Used

- Python 3.x
- FastAPI
- Uvicorn
- Scikit-learn
- Pandas
- NumPy

---

## 📊 Dataset Information

Dataset: California Housing Dataset (from Scikit-learn)

### Input Features

| Feature Name | Description |
|-------------|------------|
| MedInc | Median Income |
| HouseAge | Median House Age |
| AveRooms | Average Rooms |
| AveBedrms | Average Bedrooms |
| Population | Population in block |
| AveOccup | Average Occupancy |
| Latitude | Latitude location |
| Longitude | Longitude location |

### Target

House price (in units of $100,000)

---


