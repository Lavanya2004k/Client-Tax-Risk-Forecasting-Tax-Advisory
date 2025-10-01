import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("/Users/kdnai_kothalavanya/Desktop/ClientTaxRiskForecastingTaxAdvisory_Lavanya/enhanced_synthetic_tax_data.csv")
print("Original dataset shape:", df.shape)

categorical_cols = ["Industry", "EntityType", "GrowthPattern", "BaseSize"]
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

df = df.sort_values(by=["ClientID", "Year"]).reset_index(drop=True)

lag_features = ["Turnover", "DeductionRatio", "Compliance_Score", "TotalRiskFlags"]
for feature in lag_features:
    df[f"{feature}_Lag1"] = df.groupby("ClientID")[feature].shift(1)
    df[f"{feature}_Lag2"] = df.groupby("ClientID")[feature].shift(2)

df["Turnover_YoY_Growth"] = df.groupby("ClientID")["Turnover"].pct_change()
df["Compliance_YoY_Change"] = df.groupby("ClientID")["Compliance_Score"].diff()

df["Rolling_Risk_Mean_2Y"] = df.groupby("ClientID")["TotalRiskFlags"].rolling(2).mean().reset_index(level=0, drop=True)
df["Rolling_Risk_Mean_3Y"] = df.groupby("ClientID")["TotalRiskFlags"].rolling(3).mean().reset_index(level=0, drop=True)

df["NextYear_RiskFlags"] = df.groupby("ClientID")["TotalRiskFlags"].shift(-1)
df["NextYear_HighRisk"] = (df["NextYear_RiskFlags"] > 2).astype(int)

df_model = df.dropna().reset_index(drop=True)

print("Prepared dataset shape:", df_model.shape)
print("\nSample of prepared dataset:")
print(df_model.head())

df_model.to_csv("prepared_tax_risk_dataset.csv", index=False)
print("\nPrepared dataset saved as 'prepared_tax_risk_dataset.csv'")
