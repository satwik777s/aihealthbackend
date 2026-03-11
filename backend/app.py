from flask import Flask, request, jsonify
from flask_cors import CORS
import model
import os

app = Flask(__name__)
# Enable CORS for frontend connectivity
CORS(app)

# Static basic care suggestions map
CARE_SUGGESTIONS = {
    "Common Cold": [
        "Take proper rest",
        "Drink warm water",
        "Steam inhalation may help",
        "Take paracetamol tablet if fever occurs",
        "Monitor symptoms for 2-3 days"
    ],
    "Viral Fever": [
        "Take rest",
        "Drink plenty of water",
        "Take fever tablets like paracetamol if needed",
        "Eat light food",
        "If fever continues more than 3 days, consult a doctor"
    ],
    "Migraine": [
        "Rest in a quiet room",
        "Drink water",
        "Avoid bright screens",
        "Pain relief tablet may help"
    ],
    "Dengue": [
        "Drink loads of water and electrolytes",
        "Take proper rest",
        "Avoid self-medication other than paracetamol",
        "Seek immediate medical attention if symptoms worsen",
        "Monitor platelet counts under doctor supervision"
    ],
    "Typhoid": [
        "Maintain strict hygiene",
        "Drink boiled water only",
        "Take prescribed antibiotics strictly as per doctor",
        "Eat a highly digestible diet",
        "Do not ignore symptoms, consult a doctor"
    ],
    "Food Poisoning": [
        "Stay hydrated to replace lost fluids",
        "Rest the stomach by avoiding heavy meals",
        "Eat bland foods like toast and rice when ready",
        "Seek medical care if severe dehydration occurs",
        "Avoid dairy and oily food items"
    ],
    "COVID-19": [
        "Isolate yourself from others immediately",
        "Wear a mask when around people",
        "Monitor your oxygen levels daily",
        "Stay hydrated and get plenty of rest",
        "Seek emergency medical care if you have trouble breathing"
    ]
}

@app.route('/symptoms', methods=['GET'])
def get_symptoms():
    """Return all available symptoms for the frontend dropdown."""
    symptoms = model.get_symptoms_list()
    if not symptoms:
        return jsonify({"error": "Model not loaded. Please train first."}), 500
    return jsonify({"symptoms": symptoms})

@app.route('/predict', methods=['POST'])
def predict():
    """Predict the disease based on user symptoms."""
    data = request.json
    symptoms = data.get('symptoms', [])
    severity = data.get('severity', 'Mild')
    
    if not symptoms:
        return jsonify({"error": "No symptoms provided."}), 400
        
    result = model.predict_disease(symptoms)
    
    # Check for model error
    if "error" in result:
        return jsonify({"error": result["error"]}), 500
        
    disease = result.get('disease')
    confidence = result.get('confidence')
    risk_level = result.get('risk_level')
    
    # Adjust risk slightly based on severity input
    if severity == 'Severe' and risk_level == 'Low':
        risk_level = 'Medium'
    elif severity == 'Severe' and risk_level == 'Medium':
        risk_level = 'High'
        
    suggestions = CARE_SUGGESTIONS.get(disease, ["No detailed suggestions available. Please consult a doctor."])

    return jsonify({
        "disease": disease,
        "confidence": confidence,
        "risk_level": risk_level,
        "suggestions": suggestions,
        "disclaimer": "This system provides only general health advice. Please consult a doctor for proper medical treatment."
    })

@app.route('/chat', methods=['POST'])
def chat():
    """Simple rule-based chatbot for AI Health Assistant."""
    data = request.json
    user_message = data.get('message', '').lower()
    
    # Generic simple rule-based responses
    response = "I am a basic AI assistant. I can guide you to use the Symptom Checker. Feel free to enter symptoms or ask about diseases."
    
    if "headache" in user_message or "fever" in user_message:
        response = "It sounds like you might have symptoms common to many illnesses, such as a Cold or Migraine. Please use our Symptom Checker to enter 'fever' or 'headache' for an AI prediction."
    elif "dengue " in user_message or "covid" in user_message:
        response = "Diseases like Dengue and COVID-19 require immediate medical attention. Please consult a doctor immediately if you suspect you are infected."
    elif "hospital" in user_message or "clinic" in user_message:
        response = "You can find nearby hospitals using our Smart Hospital Finder Map after you run a disease prediction."
    elif "hi" in user_message or "hello" in user_message:
        response = "Hello! I am your AI Health Assistant. How can I help you today? You can ask me about common symptoms or how to use the predictor."
    
    return jsonify({
        "response": response
    })

if __name__ == '__main__':
    # Make sure model exists, if not attempt to train it implicitly or just run app
    if not os.path.exists("model.pkl"):
        print("Warning: model.pkl not found! Automatically attempting to train the model...")
        import train_model
        train_model.train_and_save_model()
        
        # Reload model module logic dynamically safely
        import importlib
        importlib.reload(model)

    app.run(debug=True, port=5000)
