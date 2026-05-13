from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# --- CORS CONFIGURATION ---
# This allows your Next.js frontend (on Vercel or localhost) to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, you can replace "*" with your Vercel URL for better security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- LOAD AI MODEL ---
# Make sure 'advanced_ev_model.joblib' is in the same folder as this file!
try:
    model = joblib.load('advanced_ev_model.joblib')
except Exception as e:
    print(f"Error loading model: {e}")
    # Fallback or error handling if the model isn't generated yet

# --- DATA SCHEMA ---
# This defines the exact JSON structure expected from the Next.js frontend
class EVTelemetry(BaseModel):
    speed: float
    temp: float
    soc: float
    age: float
    payload: float     # Payload weight in kg
    incline: float     # Road grade percentage

# --- PREDICTION ENDPOINT ---
@app.post("/predict")
def predict_ev_status(data: EVTelemetry):
    # 1. Map the JSON data into a 2D NumPy array for the AI
    # WARNING: The order here MUST perfectly match the order trained in train.py!
    input_data = np.array([[
        data.speed, 
        data.temp, 
        data.soc, 
        data.age, 
        data.payload, 
        data.incline
    ]])
    
    # 2. Ask the AI to make a prediction
    predictions = model.predict(input_data)
    
    # Extract and round the results
    pred_range = round(float(predictions[0][0]), 2)
    pred_soh = round(float(predictions[0][1]), 2)

    # 3. Multi-stacking Alert Logic
    # These alerts are passed dynamically to the frontend UI
    alerts = []
    
    if data.temp > 45:
        alerts.append("CRITICAL: Battery Temp Overheating (>45°C)!")
    elif data.temp < 0:
        alerts.append("WARNING: Freezing temperatures detected. Chemical efficiency reduced.")
        
    if data.soc < 15:
        alerts.append("WARNING: Low Battery. Find charging station immediately.")
        
    if data.incline < -5:
        alerts.append("INFO: Steep downhill slope. Regenerative braking active (Adding Range).")
    elif data.incline > 10:
        alerts.append("WARNING: Steep uphill climb. High energy drain.")
        
    if data.payload > 400:
        alerts.append("INFO: Heavy payload detected. Inertia penalty applied.")

    # 4. Return the packaged JSON response
    return {
        "status": "success",
        "data": {
            "predicted_range_km": pred_range,
            "predicted_soh_percent": pred_soh,
            "alerts": alerts
        }
    }