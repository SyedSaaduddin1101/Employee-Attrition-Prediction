import pandas as pd

def add_features(df):
    """Create additional features that might help prediction."""
    df = df.copy()
    # Income per year at company (rough proxy for growth)
    df['IncomePerYear'] = df['MonthlyIncome'] / (df['YearsAtCompany'] + 1)
    # Ratio of years at company to total working years
    df['CompanyTenureRatio'] = df['YearsAtCompany'] / (df['TotalWorkingYears'] + 1)
    # Average satisfaction
    df['AvgSatisfaction'] = (df['JobSatisfaction'] + df['EnvironmentSatisfaction'] + 
                             df['RelationshipSatisfaction']) / 3
    # Stagnation flag
    df['NoPromotionLong'] = (df['YearsSinceLastPromotion'] > 5).astype(int)
    return df