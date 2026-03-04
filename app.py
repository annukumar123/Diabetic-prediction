from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pickle
import numpy as np
import pandas as pd

app = FastAPI()

# Setup templates (ensure you have a 'templates' folder)
templates = Jinja2Templates(directory="templates")

# Load the dictionary of models and the scaler
with open('diabetes_model.pkl', 'rb') as f:
    loaded_models = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request, 
        "model_names": list(loaded_models.keys())
    })

@app.post("/predict")
async def predict(
    request: Request,
    algorithm: str = Form(...),
    preg: float = Form(...),
    gluc: float = Form(...),
    bp: float = Form(...),
    skin: float = Form(...),
    ins: float = Form(...),
    bmi: float = Form(...),
    dpf: float = Form(...),
    age: float = Form(...)
):
    # 1. Prepare input array
    features = np.array([[preg, gluc, bp, skin, ins, bmi, dpf, age]])
    
    # 2. Apply the saved scaler
    scaled_features = scaler.transform(features)
    
    # 3. Select model and predict
    model = loaded_models[algorithm]
    prediction = model.predict(scaled_features)[0]
    
    result = "Diabetic" if prediction == 1 else "Non-Diabetic"
    
    return templates.TemplateResponse("index.html", {
        "request": request,
        "model_names": list(loaded_models.keys()),
        "prediction_text": result,
        "selected_algo": algorithm,
        # Pass variables back to keep them in the boxes
        "preg": preg, "gluc": gluc, "bp": bp, "skin": skin,
        "ins": ins, "bmi": bmi, "dpf": dpf, "age": age
    })