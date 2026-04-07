import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import yaml
import os

def load_config():
    with open("config/config.yaml", "r") as f:
        return yaml.safe_load(f)

def generate_synthetic_data(n=1470, save_path=None):
    """Generate synthetic HR dataset (fallback if real data missing)."""
    np.random.seed(42)
    df = pd.DataFrame({
        'Age': np.random.randint(18, 65, n),
        'Attrition': np.random.choice(['Yes', 'No'], n, p=[0.16, 0.84]),
        'BusinessTravel': np.random.choice(['Travel_Rarely', 'Travel_Frequently', 'Non-Travel'], n),
        'DailyRate': np.random.randint(200, 1500, n),
        'Department': np.random.choice(['Sales', 'Research & Development', 'Human Resources'], n),
        'DistanceFromHome': np.random.randint(1, 30, n),
        'Education': np.random.randint(1, 5, n),
        'EducationField': np.random.choice(['Life Sciences', 'Medical', 'Marketing', 'Technical Degree', 'Human Resources', 'Other'], n),
        'EmployeeNumber': range(1, n+1),
        'EnvironmentSatisfaction': np.random.randint(1, 5, n),
        'Gender': np.random.choice(['Male', 'Female'], n),
        'HourlyRate': np.random.randint(30, 100, n),
        'JobInvolvement': np.random.randint(1, 5, n),
        'JobLevel': np.random.randint(1, 6, n),
        'JobRole': np.random.choice(['Sales Executive', 'Research Scientist', 'Laboratory Technician', 'Manufacturing Director', 'Healthcare Representative', 'Manager', 'Sales Representative', 'Research Director', 'Human Resources'], n),
        'JobSatisfaction': np.random.randint(1, 5, n),
        'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n),
        'MonthlyIncome': np.random.randint(2000, 20000, n),
        'MonthlyRate': np.random.randint(2000, 25000, n),
        'NumCompaniesWorked': np.random.randint(0, 10, n),
        'Over18': 'Y',
        'OverTime': np.random.choice(['Yes', 'No'], n, p=[0.25, 0.75]),
        'PercentSalaryHike': np.random.randint(10, 25, n),
        'PerformanceRating': np.random.choice([3,4], n, p=[0.85,0.15]),
        'RelationshipSatisfaction': np.random.randint(1, 5, n),
        'StandardHours': 80,
        'StockOptionLevel': np.random.randint(0, 4, n),
        'TotalWorkingYears': np.random.randint(0, 40, n),
        'TrainingTimesLastYear': np.random.randint(0, 6, n),
        'WorkLifeBalance': np.random.randint(1, 4, n),
        'YearsAtCompany': np.random.randint(0, 30, n),
        'YearsInCurrentRole': np.random.randint(0, 15, n),
        'YearsSinceLastPromotion': np.random.randint(0, 15, n),
        'YearsWithCurrManager': np.random.randint(0, 15, n)
    })
    if save_path:
        df.to_csv(save_path, index=False)
    return df

def load_data(config):
    raw_path = config['data']['raw_path']
    if os.path.exists(raw_path):
        df = pd.read_csv(raw_path)
        print(f"Loaded real data from {raw_path}")
    elif config['data']['synthetic']:
        print("Real data not found. Generating synthetic data...")
        df = generate_synthetic_data(n=config['data']['synthetic_size'], 
                                     save_path="data/synthetic/synthetic_attrition.csv")
    else:
        raise FileNotFoundError(f"No data found at {raw_path} and synthetic generation disabled.")
    return df

def preprocess(df):
    # Drop constant/irrelevant columns
    drop_cols = ['EmployeeNumber', 'Over18', 'StandardHours']
    df.drop([c for c in drop_cols if c in df.columns], axis=1, inplace=True)
    
    # Encode target
    df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})
    
    # Encode categorical features
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le
    
    return df, le_dict