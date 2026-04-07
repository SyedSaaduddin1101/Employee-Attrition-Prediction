import xgboost as xgb
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import yaml

def train_model(X, y, config):
    # Split
    test_size = config['training']['test_size']
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    # SMOTE
    if config['training']['use_smote']:
        sm = SMOTE(random_state=42)
        X_train, y_train = sm.fit_resample(X_train, y_train)
    
    # Scale pos weight
    scale = len(y_train[y_train==0]) / len(y_train[y_train==1])
    
    model = xgb.XGBClassifier(
        scale_pos_weight=scale,
        n_estimators=config['model']['n_estimators'],
        max_depth=config['model']['max_depth'],
        learning_rate=config['model']['learning_rate'],
        subsample=config['model']['subsample'],
        colsample_bytree=config['model']['colsample_bytree'],
        random_state=config['model']['random_state'],
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model, X_val, y_val