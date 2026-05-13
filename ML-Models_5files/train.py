import pandas as pd
import numpy as np
import random
from sklearn.ensemble import RandomForestRegressor
import joblib

def generate_realistic_ev_data(num_samples=5000):
    print(f"Generating {num_samples} rows of heuristic EV data...")
    data = []
    
    for _ in range(num_samples):
        # 1. Randomized Real-World Inputs
        speed_kmh = random.uniform(0, 150)         # 0 to 150 km/h
        temp_c = random.uniform(-10, 50)           # -10°C to 50°C
        soc_percent = random.uniform(5, 100)       # 5% to 100% Battery
        age_months = random.uniform(0, 120)        # 0 to 10 years old
        payload_kg = random.uniform(0, 500)        # Passengers & Luggage
        incline_percent = random.uniform(-15, 15)  # -15% (downhill) to +15% (uphill)

        # 2. Heuristic Physics Engine (The Logic)
        
        # Base Range: Assume a perfect 450km range at 100% SOC (no other factors)
        base_range = (soc_percent / 100) * 450 

        # Speed Penalty: Air resistance increases exponentially over 60 km/h
        speed_penalty = ((speed_kmh - 60) ** 1.5) * 0.06 if speed_kmh > 60 else 0
        
        # Temp Penalty: Batteries hate extreme cold and extreme heat (Ideal is 25°C)
        temp_penalty = abs(25 - temp_c) * 1.5
        
        # Age Penalty: Older batteries hold less charge overall
        age_penalty = age_months * 0.35
        
        # Weight Penalty: More mass requires more energy to move
        weight_penalty = (payload_kg / 100) * 5.0 

        # Incline Impact: Uphill drains heavily, Downhill uses regenerative braking
        if incline_percent > 0:
            incline_impact = (incline_percent ** 1.4) * 4.0  # Fights gravity
        else:
            incline_impact = incline_percent * 3.0           # Negative number = adds range!

        # 3. Calculate Final Target Variables
        # Apply all penalties to the base range
        final_range = base_range - speed_penalty - temp_penalty - age_penalty - weight_penalty - incline_impact
        final_range = max(0, round(final_range, 2)) # Prevent negative range
        
        # SOH Degradation calculation
        base_soh = 100 - (age_months * 0.22)
        # Heavy loads on steep hills permanently stress the battery over time
        stress_degradation = (payload_kg * max(0, incline_percent)) * 0.0001
        final_soh = max(0, min(100, round(base_soh - stress_degradation, 2)))

        # Append to our dataset
        data.append([
            round(speed_kmh, 1), round(temp_c, 1), round(soc_percent, 1), 
            round(age_months, 1), round(payload_kg, 1), round(incline_percent, 1), 
            final_range, final_soh
        ])

    # 4. Save to CSV
    columns = ['speed', 'temp', 'soc', 'age', 'payload', 'incline', 'range', 'soh']
    df = pd.DataFrame(data, columns=columns)
    df.to_csv('ev_synthetic_dataset.csv', index=False)
    print("Dataset saved as 'ev_synthetic_dataset.csv'")
    return df

# Generate the data
df = generate_realistic_ev_data(5000)

# Train the Random Forest Model
print("Training the Random Forest Regressor on the new dataset...")
X = df[['speed', 'temp', 'soc', 'age', 'payload', 'incline']]
y = df[['range', 'soh']]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Save the trained AI model
joblib.dump(model, 'advanced_ev_model.joblib')
print("Model trained and saved as 'advanced_ev_model.joblib'! 🚀")