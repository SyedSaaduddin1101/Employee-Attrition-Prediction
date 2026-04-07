import sys
sys.path.append('src')
from data_preprocessing import load_data, preprocess
from feature_engineering import add_features
from model_training import train_model
from evaluation import evaluate
import joblib
import yaml

def main():
    # Load config
    with open("config/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Load and preprocess data
    df = load_data(config)
    df, encoders = preprocess(df)
    df = add_features(df)
    
    # Save processed data
    df.to_csv(config['data']['processed_path'], index=False)
    
    # Separate features/target
    X = df.drop('Attrition', axis=1)
    y = df['Attrition']
    
    # Train
    model, X_val, y_val = train_model(X, y, config)
    
    # Evaluate
    evaluate(model, X_val, y_val, X.columns.tolist())
    
    # Save artifacts
    joblib.dump(model, "models/attrition_model.pkl")
    joblib.dump(encoders, "models/label_encoders.pkl")
    joblib.dump(X.columns.tolist(), "models/feature_names.pkl")
    print("✅ Model and encoders saved to models/")

if __name__ == "__main__":
    main()