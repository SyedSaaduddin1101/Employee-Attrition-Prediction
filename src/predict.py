import pandas as pd
import joblib
import shap
import numpy as np

class AttritionPredictor:
    def __init__(self, model_path, encoders_path, feature_names_path):
        self.model = joblib.load(model_path)
        self.encoders = joblib.load(encoders_path)
        self.feature_names = joblib.load(feature_names_path)
        # Pre-compute SHAP explainer (TreeExplainer for XGBoost)
        self.explainer = shap.TreeExplainer(self.model)
    
    def predict(self, employee_dict):
        """Return probability (float) and SHAP values (array)."""
        # Convert to DataFrame
        df = pd.DataFrame([employee_dict])
        # Encode categoricals
        for col, le in self.encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col])
        # Ensure all features present
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names]
        
        # Probability
        proba = self.model.predict_proba(df)[0, 1]
        
        # SHAP values (for this single prediction)
        shap_values = self.explainer.shap_values(df)
        # shap_values shape: (n_samples, n_features) – take first row
        shap_values = shap_values[0] if len(shap_values.shape) > 1 else shap_values
        
        return proba, shap_values
    
    def predict_batch(self, df):
        """Predict for a DataFrame (batch)."""
        # Encode categoricals
        for col, le in self.encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col])
        # Fill missing features
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names]
        probas = self.model.predict_proba(df)[:, 1]
        return probas