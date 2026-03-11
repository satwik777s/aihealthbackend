import pickle
import numpy as np
import os

SCRIPT_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(SCRIPT_DIR, "model.pkl")

# Load model globally to avoid loading it on every request
try:
    with open(MODEL_PATH, 'rb') as f:
        data = pickle.load(f)
        rf_model = data['model']
        valid_symptoms = data['symptoms']
except FileNotFoundError:
    rf_model = None
    valid_symptoms = []

def get_symptoms_list():
    """Return the list of valid symptoms from the trained model."""
    return valid_symptoms

def predict_disease(user_symptoms):
    """
    Given a list of symptoms, predict the disease.
    Returns the predicted disease and a mock confidence score.
    """
    if rf_model is None:
        return {"error": "Model not loaded. Please run train_model.py first."}
        
    # Create input vector initialized with 0
    input_vector = np.zeros(len(valid_symptoms))
    
    # Set 1 for the symptoms that the user has
    for symptom in user_symptoms:
        # Standardize matching
        s = symptom.strip().lower()
        if s in valid_symptoms:
            index = valid_symptoms.index(s)
            input_vector[index] = 1
            
    # Reshape for single prediction
    input_array = input_vector.reshape(1, -1)
    
    # Predict disease and probabilities
    try:
        predicted = rf_model.predict(input_array)[0]
        
        # Get Max probability as confidence
        probs = rf_model.predict_proba(input_array)[0]
        confidence = round(max(probs) * 100, 2)
        
        # Determine risk level based on standard diseases and confidence
        high_risk = ["COVID-19", "Dengue", "Typhoid", "Food Poisoning"]
        if predicted in high_risk or confidence > 85:
            risk = "High"
        elif confidence > 60:
            risk = "Medium"
        else:
            risk = "Low"
            
        return {
            "disease": predicted,
            "confidence": confidence,
            "risk_level": risk
        }
    except Exception as e:
        return {"error": str(e)}
