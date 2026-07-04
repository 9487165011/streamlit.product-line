import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
np.random.seed(42)
n_records = 10194

divisions = ['Chocolate', 'Sugar', 'Other']
regions = ['Northeast', 'Southeast', 'Midwest', 'West']
div_choices = np.random.choice(divisions, size=n_records, p=[0.928, 0.052, 0.020])

data = pd.DataFrame({
    'Transaction_ID': range(10001, 10001 + n_records),
    'Division': div_choices,
    'Region': np.random.choice(regions, size=n_records),
    'Units_Sold': np.random.randint(10, 500, size=n_records)
})
def apply_pricing(row):
    units = row['Units_Sold']
    if row['Division'] == 'Chocolate':
        unit_price = np.random.uniform(5.0, 15.0)
        unit_cost = unit_price * np.random.uniform(0.30, 0.38) 
    elif row['Division'] == 'Sugar':
        unit_price = np.random.uniform(3.0, 10.0)
        unit_cost = unit_price * np.random.uniform(0.35, 0.45)
    else: 
        unit_price = np.random.uniform(4.0, 12.0)
        unit_cost = unit_price * np.random.uniform(0.48, 0.52) 
      rev = units * unit_price
    cost = units * unit_cost
    return pd.Series([rev, cost])

data[['Total_Revenue', 'Total_Cost']] = data.apply(apply_pricing, axis=1)
# Feature engineering 
data['Gross_Profit'] = data['Total_Revenue'] - data['Total_Cost']
data['Gross_Margin_Pct'] = (data['Gross_Profit'] / data['Total_Revenue']) * 100
data['Margin_Performance_Class'] = np.where(data['Gross_Margin_Pct'] >= 65.0, 'High Performance', 'Low Performance/Risk')
div_summary = data.groupby('Division').agg(
    Total_Revenue=('Total_Revenue', 'sum'),
    Total_Gross_Profit=('Gross_Profit', 'sum'),
    Average_Margin=('Gross_Margin_Pct', 'mean')
).reset_index()
div_summary['Revenue_Share_%'] = (div_summary['Total_Revenue'] / div_summary['Total_Revenue'].sum()) * 100
X = pd.get_dummies(data[['Division', 'Region', 'Units_Sold']], drop_first=True)
y = data['Margin_Performance_Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
# Fit Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)
print("="*65)
print("NASSAU CANDY DISTRIBUTORS - PORTFOLIO PERFORMANCE REPORT")
print("="*65)
print(f"Total Transactions Parsed: {n_records:,}")
print(f"Overall Corporate Gross Margin: {data['Gross_Profit'].sum() / data['Total_Revenue'].sum() * 100:.1f}%\n")
print("--- DIVISIONAL METRICS & PROFIT SHARE ---")
print(div_summary.to_string(index=False, formatters={
    'Total_Revenue': '${:,.2f}'.format,
    'Total_Gross_Profit': '${:,.2f}'.format,
    'Average_Margin': '{:.2f}%'.format,
    'Revenue_Share_%': '{:.2f}%'.format
}))
print("\n" + "—"*65 + "\n")
print("   ML MARGIN RISK PREDICTION MODEL (TEST EVALUATION)  ")
print("—"*65)
print(classification_report(y_test, y_pred))
importances = rf_model.feature_importances_
feat_names = X.columns
feature_imp_df = pd.DataFrame({'Feature': feat_names, 'Importance': importances}).sort_values(by='Importance', ascending=False)
print("--- TOP PREDICTIVE INDICATORS FOR MARGIN PERFORMANCE ---")
print(feature_imp_df.to_string(index=False, formatters={'Importance': '{:.4f}'.format}))
