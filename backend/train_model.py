import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import os

def train_and_save_model():
    # Load dataset
    script_dir = os.path.dirname(__file__)
    dataset_path = os.path.join(script_dir, "dataset.csv")
    
    if not os.path.exists(dataset_path):
        print("Dataset not found. Please ensure dataset.csv is in the backend directory.")
        return

    df = pd.read_csv(dataset_path)
    
    # Check if 'disease' column exists
    if 'disease' not in df.columns:
        print("Error: 'disease' column not found in dataset")
        return

    # Features and target
    X = df.drop(columns=['disease'])
    y = df['disease']
    
    # List of symptoms (features)
    symptoms = list(X.columns)
    
    # Train test split (though small dataset, we just train on all for simplicity)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Calculate simple accuracy on train for logging
    accuracy = rf_model.score(X_test, y_test)
    print(f"Model trained successfully! Test Accuracy: {accuracy * 100:.2f}%")
    
    # Save the model and symptoms list
    model_data = {
        'model': rf_model,
        'symptoms': symptoms
    }
    
    model_path = os.path.join(script_dir, "model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
        
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save_model()
