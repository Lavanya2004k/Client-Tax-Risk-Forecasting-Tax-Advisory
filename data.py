import pandas as pd
import numpy as np
import random
from faker import Faker
from datetime import datetime, timedelta
import math

fake = Faker('en_IN') 
random.seed(42)  
np.random.seed(42)

NUM_CLIENTS = 50
YEARS = [2019, 2020, 2021, 2022, 2023]
INDUSTRIES = ["IT", "Manufacturing", "Retail", "Finance", "Healthcare", "Textiles", "Pharmaceuticals", "Construction"]

# Indian Tax Compliance Thresholds and Rules
TAX_THRESHOLDS = {
    'turnover_audit_limit': 10000000,  # 1 crore for audit requirement
    'max_cash_transaction': 200000,    # 2 lakh limit per transaction
    'tds_threshold': 40000,           # TDS applicable threshold
    'gst_threshold': 2000000,         # 20 lakh GST registration threshold
    'advance_tax_threshold': 10000    # Advance tax payment threshold
}

# Industry-specific compliance patterns
INDUSTRY_COMPLIANCE_PATTERNS = {
    "IT": {"typical_deduction_ratio": 0.15, "audit_probability": 0.08, "documentation_standard": 0.85},
    "Manufacturing": {"typical_deduction_ratio": 0.35, "audit_probability": 0.12, "documentation_standard": 0.75},
    "Retail": {"typical_deduction_ratio": 0.25, "audit_probability": 0.15, "documentation_standard": 0.70},
    "Finance": {"typical_deduction_ratio": 0.12, "audit_probability": 0.06, "documentation_standard": 0.90},
    "Healthcare": {"typical_deduction_ratio": 0.20, "audit_probability": 0.10, "documentation_standard": 0.80},
    "Textiles": {"typical_deduction_ratio": 0.30, "audit_probability": 0.18, "documentation_standard": 0.65},
    "Pharmaceuticals": {"typical_deduction_ratio": 0.25, "audit_probability": 0.09, "documentation_standard": 0.85},
    "Construction": {"typical_deduction_ratio": 0.40, "audit_probability": 0.25, "documentation_standard": 0.60}
}

def generate_client_profile(client_id):
    """Generate realistic client profile with tax behavior tendencies"""
    industry = random.choice(INDUSTRIES)
    entity_type = random.choice(["Private Limited", "LLP", "Partnership", "Proprietorship"])
    
    # Assign risk tendency based on industry and entity type
    base_risk = INDUSTRY_COMPLIANCE_PATTERNS[industry]["audit_probability"]
    entity_risk_multiplier = {
        "Private Limited": 0.8,
        "LLP": 1.0,
        "Partnership": 1.2,
        "Proprietorship": 1.5
    }
    
    risk_tendency = min(base_risk * entity_risk_multiplier[entity_type] * random.uniform(0.5, 2.0), 0.9)
    
    return {
        "ClientID": client_id,
        "ClientName": fake.company(),
        "Industry": industry,
        "EntityType": entity_type,
        "RiskTendency": risk_tendency,
        "GrowthPattern": random.choice(["Stable", "Growing", "Declining", "Volatile"]),
        "BaseSize": random.choice(["Small", "Medium", "Large"]),
        "Management_Quality": random.uniform(0.3, 0.95),  # Affects compliance behavior
        "Tax_Planning_Sophistication": random.uniform(0.2, 0.9)
    }

def calculate_base_financials(profile, year):
    """Calculate realistic turnover with industry and economic factors"""
    base_turnover_ranges = {
        "Small": (500000, 20000000),      # 5L to 2Cr
        "Medium": (20000000, 100000000),   # 2Cr to 10Cr  
        "Large": (100000000, 500000000)    # 10Cr to 50Cr
    }
    
    min_turnover, max_turnover = base_turnover_ranges[profile["BaseSize"]]
    base_turnover = random.uniform(min_turnover, max_turnover)
    
    # Year-over-year growth patterns
    year_index = YEARS.index(year)
    growth_multipliers = {
        "Stable": [1.0, 1.02, 0.88, 1.05, 1.08],    # COVID impact in 2021
        "Growing": [1.0, 1.15, 0.75, 1.25, 1.35],   # More volatile
        "Declining": [1.0, 0.95, 0.70, 0.85, 0.82], # Continued decline
        "Volatile": [1.0, 0.60, 1.40, 0.90, 1.30]   # High volatility
    }
    
    # COVID-19 economic impact (realistic for Indian economy)
    covid_impact = {
        2019: 1.0,
        2020: random.uniform(0.7, 0.95),   # Lockdown impact
        2021: random.uniform(0.65, 1.10),  # Recovery started
        2022: random.uniform(0.95, 1.20),  # Economic recovery
        2023: random.uniform(1.05, 1.25)   # Post-COVID growth
    }
    
    growth_factor = growth_multipliers[profile["GrowthPattern"]][year_index]
    covid_factor = covid_impact[year]
    
    # Industry-specific factors
    industry_multipliers = {
        "IT": random.uniform(1.2, 1.5),           # IT boom
        "Manufacturing": random.uniform(0.9, 1.1), # Steady
        "Retail": random.uniform(0.8, 1.0),       # E-commerce disruption
        "Finance": random.uniform(1.0, 1.2),      # Digital finance growth
        "Healthcare": random.uniform(1.1, 1.3),   # Pandemic boost
        "Textiles": random.uniform(0.7, 0.9),     # Export challenges
        "Pharmaceuticals": random.uniform(1.1, 1.4), # Pandemic demand
        "Construction": random.uniform(0.8, 1.1)   # Infrastructure projects
    }
    
    final_turnover = base_turnover * growth_factor * covid_factor * industry_multipliers[profile["Industry"]]
    return max(final_turnover, 100000)  # Minimum 1 lakh

def calculate_realistic_expenses(turnover, profile, year):
    """Calculate expenses based on industry norms and tax optimization behavior"""
    industry = profile["Industry"]
    patterns = INDUSTRY_COMPLIANCE_PATTERNS[industry]
    
    # Salary expenses (varies by industry)
    salary_ratios = {
        "IT": (0.45, 0.65),
        "Manufacturing": (0.15, 0.30),
        "Retail": (0.20, 0.35),
        "Finance": (0.40, 0.55),
        "Healthcare": (0.35, 0.50),
        "Textiles": (0.20, 0.35),
        "Pharmaceuticals": (0.30, 0.45),
        "Construction": (0.25, 0.40)
    }
    
    salary_ratio = random.uniform(*salary_ratios[industry])
    salary_expense = turnover * salary_ratio
    
    # Depreciation (asset-heavy industries have higher depreciation)
    depreciation_ratios = {
        "IT": (0.02, 0.05),
        "Manufacturing": (0.08, 0.15),
        "Retail": (0.03, 0.07),
        "Finance": (0.02, 0.05),
        "Healthcare": (0.06, 0.12),
        "Textiles": (0.08, 0.15),
        "Pharmaceuticals": (0.05, 0.10),
        "Construction": (0.06, 0.12)
    }
    
    depreciation_ratio = random.uniform(*depreciation_ratios[industry])
    depreciation = turnover * depreciation_ratio
    
    # Other operating expenses
    other_expense_ratio = random.uniform(0.15, 0.35)
    other_expenses = turnover * other_expense_ratio
    
    # Deductions strategy based on risk tendency and sophistication
    base_deduction_ratio = patterns["typical_deduction_ratio"]
    
    # Aggressive tax planning multiplier
    if profile["Tax_Planning_Sophistication"] > 0.7 and profile["RiskTendency"] > 0.5:
        deduction_multiplier = random.uniform(1.3, 2.0)  # Aggressive deductions
    elif profile["Tax_Planning_Sophistication"] > 0.5:
        deduction_multiplier = random.uniform(1.1, 1.4)  # Moderate optimization
    else:
        deduction_multiplier = random.uniform(0.8, 1.1)  # Conservative
    
    deductions_claimed = turnover * base_deduction_ratio * deduction_multiplier
    
    # TDS calculation (based on salary expense)
    tds_rate = 0.10  # Approximate TDS rate
    tds_deducted = salary_expense * tds_rate
    
    # GST ITC (Input Tax Credit) - realistic for business
    if turnover > TAX_THRESHOLDS['gst_threshold']:
        gst_itc_ratio = random.uniform(0.02, 0.08)  # 2-8% of turnover as ITC
        gst_itc_claimed = turnover * gst_itc_ratio
    else:
        gst_itc_claimed = 0
    
    # Cash transaction ratio (higher risk in certain industries)
    cash_prone_industries = ["Retail", "Construction", "Textiles"]
    if industry in cash_prone_industries:
        base_cash_ratio = random.uniform(0.05, 0.25)
    else:
        base_cash_ratio = random.uniform(0.01, 0.10)
    
    # Risk tendency affects cash usage
    if profile["RiskTendency"] > 0.6:
        cash_transaction_ratio = base_cash_ratio * random.uniform(1.5, 2.5)
    else:
        cash_transaction_ratio = base_cash_ratio
    
    cash_transaction_ratio = min(cash_transaction_ratio, 0.4)  # Cap at 40%
    
    return {
        "SalaryExpense": round(salary_expense, 2),
        "Depreciation": round(depreciation, 2),
        "OtherExpenses": round(other_expenses, 2),
        "DeductionsClaimed": round(deductions_claimed, 2),
        "GST_ITC_Claimed": round(gst_itc_claimed, 2),
        "TDS_Deducted": round(tds_deducted, 2),
        "CashTransactionRatio": round(cash_transaction_ratio, 3)
    }

def calculate_fuzzy_compliance_score(profile, financials, turnover, risks):
    """
    Fuzzy logic-based compliance score calculation
    Uses multiple membership functions and fuzzy rules
    """
    
    # Membership functions for different parameters
    def deduction_membership(deduction_ratio):
        """Fuzzy membership for deduction ratio"""
        if deduction_ratio <= 0.15:
            return {"conservative": 1.0, "moderate": 0.0, "aggressive": 0.0}
        elif deduction_ratio <= 0.25:
            moderate = (deduction_ratio - 0.15) / 0.10
            conservative = 1.0 - moderate
            return {"conservative": conservative, "moderate": moderate, "aggressive": 0.0}
        elif deduction_ratio <= 0.40:
            aggressive = (deduction_ratio - 0.25) / 0.15
            moderate = 1.0 - aggressive
            return {"conservative": 0.0, "moderate": moderate, "aggressive": aggressive}
        else:
            return {"conservative": 0.0, "moderate": 0.0, "aggressive": 1.0}
    
    def cash_membership(cash_ratio):
        """Fuzzy membership for cash transaction ratio"""
        if cash_ratio <= 0.05:
            return {"low": 1.0, "medium": 0.0, "high": 0.0}
        elif cash_ratio <= 0.15:
            medium = (cash_ratio - 0.05) / 0.10
            low = 1.0 - medium
            return {"low": low, "medium": medium, "high": 0.0}
        elif cash_ratio <= 0.30:
            high = (cash_ratio - 0.15) / 0.15
            medium = 1.0 - high
            return {"low": 0.0, "medium": medium, "high": high}
        else:
            return {"low": 0.0, "medium": 0.0, "high": 1.0}
    
    def risk_membership(total_risks):
        """Fuzzy membership for total risk flags"""
        if total_risks <= 1:
            return {"low": 1.0, "medium": 0.0, "high": 0.0}
        elif total_risks <= 3:
            medium = (total_risks - 1) / 2
            low = 1.0 - medium
            return {"low": low, "medium": medium, "high": 0.0}
        elif total_risks <= 5:
            high = (total_risks - 3) / 2
            medium = 1.0 - high
            return {"low": 0.0, "medium": medium, "high": high}
        else:
            return {"low": 0.0, "medium": 0.0, "high": 1.0}
    
    # Calculate input memberships
    deduction_ratio = financials["DeductionsClaimed"] / turnover
    cash_ratio = financials["CashTransactionRatio"]
    total_risks = sum(risks.values())
    
    ded_membership = deduction_membership(deduction_ratio)
    cash_membership_val = cash_membership(cash_ratio)
    risk_membership_val = risk_membership(total_risks)
    
    # Fuzzy rules for compliance scoring
    rules = [
        # (deduction, cash, risk) -> compliance_score
        ("conservative", "low", "low", 95),
        ("conservative", "low", "medium", 85),
        ("conservative", "low", "high", 75),
        ("conservative", "medium", "low", 80),
        ("conservative", "medium", "medium", 70),
        ("conservative", "medium", "high", 60),
        ("conservative", "high", "low", 65),
        ("conservative", "high", "medium", 55),
        ("conservative", "high", "high", 45),
        
        ("moderate", "low", "low", 85),
        ("moderate", "low", "medium", 75),
        ("moderate", "low", "high", 65),
        ("moderate", "medium", "low", 70),
        ("moderate", "medium", "medium", 60),
        ("moderate", "medium", "high", 50),
        ("moderate", "high", "low", 55),
        ("moderate", "high", "medium", 45),
        ("moderate", "high", "high", 35),
        
        ("aggressive", "low", "low", 70),
        ("aggressive", "low", "medium", 60),
        ("aggressive", "low", "high", 50),
        ("aggressive", "medium", "low", 55),
        ("aggressive", "medium", "medium", 45),
        ("aggressive", "medium", "high", 35),
        ("aggressive", "high", "low", 40),
        ("aggressive", "high", "medium", 30),
        ("aggressive", "high", "high", 20),
    ]
    
    # Calculate weighted compliance score using fuzzy inference
    total_weight = 0
    weighted_score = 0
    
    for ded_level, cash_level, risk_level, score in rules:
        # Calculate rule activation strength
        activation = min(
            ded_membership[ded_level],
            cash_membership_val[cash_level],
            risk_membership_val[risk_level]
        )
        
        weighted_score += activation * score
        total_weight += activation
    
    if total_weight > 0:
        base_compliance_score = weighted_score / total_weight
    else:
        base_compliance_score = 50  # Default fallback
    
    # Adjust for management quality and industry standards
    industry_adjustment = INDUSTRY_COMPLIANCE_PATTERNS[profile["Industry"]]["documentation_standard"] * 10
    management_adjustment = (profile["Management_Quality"] - 0.5) * 20
    
    final_score = base_compliance_score + (industry_adjustment - 5) + management_adjustment
    
    # Ensure score is between 20 and 100
    return max(20, min(100, final_score))

def generate_intelligent_risk_flags(profile, financials, turnover, year):
    """Generate correlated risk flags based on realistic tax compliance scenarios"""
    
    risks = {}
    deduction_ratio = financials["DeductionsClaimed"] / turnover
    cash_ratio = financials["CashTransactionRatio"]
    
    # Risk correlations and thresholds based on Indian tax law
    
    # 1. TDS Default Risk
    tds_coverage = financials["TDS_Deducted"] / financials["SalaryExpense"] if financials["SalaryExpense"] > 0 else 0
    tds_risk_prob = 0.05
    if tds_coverage < 0.08:  # Less than minimum TDS rate
        tds_risk_prob = 0.25
    if cash_ratio > 0.2:  # High cash transactions increase TDS risk
        tds_risk_prob *= 1.8
    if profile["Management_Quality"] < 0.5:
        tds_risk_prob *= 1.5
    
    risks["Risk_TDS_Default"] = int(np.random.rand() < tds_risk_prob)
    
    # 2. Aggressive Deductions Risk
    industry_avg_deduction = INDUSTRY_COMPLIANCE_PATTERNS[profile["Industry"]]["typical_deduction_ratio"]
    deduction_deviation = deduction_ratio / industry_avg_deduction
    
    agg_ded_prob = 0.08
    if deduction_deviation > 1.5:  # 50% above industry average
        agg_ded_prob = 0.4
    elif deduction_deviation > 1.2:  # 20% above average
        agg_ded_prob = 0.2
    
    risks["Risk_Aggressive_Deductions"] = int(np.random.rand() < agg_ded_prob)
    
    # 3. GST ITC Mismatch Risk
    gst_risk_prob = 0.06
    if profile["Industry"] in ["Manufacturing", "Retail", "Textiles"]:
        gst_risk_prob = 0.12  # Higher for goods-dealing businesses
    if turnover > TAX_THRESHOLDS['turnover_audit_limit']:
        gst_risk_prob *= 1.3  # Higher scrutiny for larger businesses
    
    risks["Risk_GST_ITC_Mismatch"] = int(np.random.rand() < gst_risk_prob)
    
    # 4. Transfer Pricing Risk (for larger entities)
    tp_risk_prob = 0.02
    if profile["BaseSize"] == "Large" and profile["EntityType"] == "Private Limited":
        tp_risk_prob = 0.15
    elif profile["BaseSize"] == "Medium":
        tp_risk_prob = 0.05
    
    risks["Risk_Transfer_Pricing"] = int(np.random.rand() < tp_risk_prob)
    
    # 5. Depreciation Error Risk
    dep_ratio = financials["Depreciation"] / turnover
    expected_dep = {
        "Manufacturing": 0.12,
        "Construction": 0.10,
        "Healthcare": 0.08,
        "IT": 0.03
    }.get(profile["Industry"], 0.06)
    
    dep_risk_prob = 0.08
    if abs(dep_ratio - expected_dep) > 0.05:  # Significant deviation
        dep_risk_prob = 0.20
    
    risks["Risk_Depreciation_Error"] = int(np.random.rand() < dep_risk_prob)
    
    # 6. Cash Transaction Risk
    cash_risk_prob = 0.05
    if cash_ratio > 0.15:  # Above comfortable limit
        cash_risk_prob = 0.3
    elif cash_ratio > 0.10:
        cash_risk_prob = 0.15
    
    risks["Risk_Cash_Transaction"] = int(np.random.rand() < cash_risk_prob)
    
    # 7. Late Filing Risk (correlated with management quality)
    late_filing_prob = 0.1
    if profile["Management_Quality"] < 0.4:
        late_filing_prob = 0.4
    elif profile["Management_Quality"] < 0.6:
        late_filing_prob = 0.25
    
    # COVID years had higher filing delays
    if year in [2020, 2021]:
        late_filing_prob *= 1.5
    
    risks["Risk_Late_Filing"] = int(np.random.rand() < late_filing_prob)
    
    # 8. Documentation Issues Risk
    doc_standard = INDUSTRY_COMPLIANCE_PATTERNS[profile["Industry"]]["documentation_standard"]
    doc_risk_prob = (1 - doc_standard) * 0.3
    
    if profile["Management_Quality"] < 0.5:
        doc_risk_prob *= 2.0
    
    risks["Risk_Documentation_Issues"] = int(np.random.rand() < doc_risk_prob)
    
    return risks

def generate_compliance_metrics(profile, risks, financials, turnover, year):
    """Generate realistic compliance metrics with proper correlations"""
    
    total_risks = sum(risks.values())
    
    # Filing delay calculation
    base_delay = 0
    if risks.get("Risk_Late_Filing", 0):
        # Delay based on management quality and risk profile
        if profile["Management_Quality"] < 0.3:
            base_delay = random.randint(30, 90)  # Significant delays
        elif profile["Management_Quality"] < 0.6:
            base_delay = random.randint(15, 45)  # Moderate delays
        else:
            base_delay = random.randint(7, 30)   # Minor delays
    else:
        base_delay = random.randint(0, 10)  # On-time filers
    
    # COVID impact on filing delays
    if year in [2020, 2021]:
        base_delay = int(base_delay * random.uniform(1.2, 1.8))
    
    # Audit history (based on size and risk profile)
    audit_prob = INDUSTRY_COMPLIANCE_PATTERNS[profile["Industry"]]["audit_probability"]
    
    # Larger businesses have higher audit probability
    if turnover > TAX_THRESHOLDS['turnover_audit_limit']:
        audit_prob *= 2.0
    
    # Risk flags increase audit probability
    if total_risks > 3:
        audit_prob *= 2.5
    elif total_risks > 2:
        audit_prob *= 1.5
    
    audit_history = int(np.random.rand() < audit_prob)
    
    # Penalty calculation (realistic penalty structure)
    penalty_amount = 0
    if total_risks > 0 and np.random.rand() < (total_risks * 0.08):
        # Penalty based on turnover and severity of violations
        base_penalty = turnover * 0.001  # 0.1% of turnover as base
        risk_multiplier = 1 + (total_risks * 0.5)
        penalty_amount = base_penalty * risk_multiplier * random.uniform(0.5, 2.0)
        penalty_amount = min(penalty_amount, turnover * 0.05)  # Cap at 5% of turnover
    
    # Documentation score using fuzzy logic principles
    base_doc_score = INDUSTRY_COMPLIANCE_PATTERNS[profile["Industry"]]["documentation_standard"] * 100
    
    # Adjust based on management quality
    management_factor = (profile["Management_Quality"] - 0.5) * 40
    
    # Risk penalties
    risk_penalty = total_risks * 8
    
    documentation_score = base_doc_score + management_factor - risk_penalty
    documentation_score = max(30, min(100, documentation_score))  # Bound between 30-100
    
    # Compliance score using fuzzy logic
    compliance_score = calculate_fuzzy_compliance_score(profile, financials, turnover, risks)
    
    return {
        "Filing_Delay_Days": base_delay,
        "Audit_History": audit_history,
        "Penalty_Amount": round(penalty_amount, 2),
        "Documentation_Score": round(documentation_score, 1),
        "Compliance_Score": round(compliance_score, 1)
    }

def generate_enhanced_tax_data(num_clients=NUM_CLIENTS, years=YEARS):
    """Main function to generate realistic tax data with proper compliance logic"""
    
    print(f"Generating enhanced tax data for {num_clients} clients across {len(years)} years...")
    print("Using fuzzy logic for compliance scoring and realistic tax behavior patterns...")
    
    # Generate persistent client profiles
    client_profiles = {}
    for client_id in range(1, num_clients + 1):
        client_profiles[client_id] = generate_client_profile(client_id)
    
    records = []
    client_previous_risks = {}
    
    for year in years:
        print(f"Processing year {year}...")
        
        for client_id in range(1, num_clients + 1):
            profile = client_profiles[client_id]
            
            # Calculate financials
            turnover = calculate_base_financials(profile, year)
            financials = calculate_realistic_expenses(turnover, profile, year)
            
            # Generate intelligent risk flags
            risks = generate_intelligent_risk_flags(profile, financials, turnover, year)
            
            # Add risk persistence (some risks tend to repeat)
            previous_risks = client_previous_risks.get(client_id, {})
            for risk_name, had_risk in previous_risks.items():
                if had_risk and risk_name in risks:
                    # 60% chance of risk persistence
                    if np.random.rand() < 0.6:
                        risks[risk_name] = 1
            
            client_previous_risks[client_id] = risks.copy()
            
            # Generate compliance metrics
            compliance_metrics = generate_compliance_metrics(profile, risks, financials, turnover, year)
            
            # Build final record
            record = {
                "ClientID": client_id,
                "ClientName": profile["ClientName"],
                "Industry": profile["Industry"],
                "EntityType": profile["EntityType"],
                "Year": year,
                "Turnover": round(turnover, 2),
                "GrowthPattern": profile["GrowthPattern"],
                "BaseSize": profile["BaseSize"]
            }
            
            # Add financial metrics
            record.update({k: round(v, 2) if isinstance(v, float) else v for k, v in financials.items()})
            
            # Add risk flags
            record.update(risks)
            
            # Add compliance metrics
            record.update(compliance_metrics)
            
            # Add derived ratios and metrics
            record.update({
                "DeductionRatio": round(financials["DeductionsClaimed"] / turnover, 4),
                "SalaryRatio": round(financials["SalaryExpense"] / turnover, 4),
                "DepreciationRatio": round(financials["Depreciation"] / turnover, 4),
                "TotalRiskFlags": sum(risks.values()),
                "RiskTendency": round(profile["RiskTendency"], 3),
                "Management_Quality": round(profile["Management_Quality"], 3),
                "Tax_Planning_Sophistication": round(profile["Tax_Planning_Sophistication"], 3)
            })
            
            records.append(record)
    
    df = pd.DataFrame(records)
    print(f"\nDataset generation complete!")
    print(f"Total records: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Years: {sorted(df['Year'].unique())}")
    
    return df

def validate_data_quality(df):
    """Validate the quality and realism of generated data"""
    print("\n" + "="*50)
    print("DATA QUALITY VALIDATION")
    print("="*50)
    
    # Check compliance score distribution
    print(f"Compliance Score Statistics:")
    print(f"- Mean: {df['Compliance_Score'].mean():.1f}")
    print(f"- Std: {df['Compliance_Score'].std():.1f}")
    print(f"- Range: {df['Compliance_Score'].min():.1f} - {df['Compliance_Score'].max():.1f}")
    
    # Validate fuzzy logic relationships
    print(f"\nRisk-Compliance Correlations:")
    correlation_matrix = df[['TotalRiskFlags', 'Compliance_Score', 'DeductionRatio', 'CashTransactionRatio']].corr()
    print(f"- Risk Flags vs Compliance Score: {correlation_matrix.loc['TotalRiskFlags', 'Compliance_Score']:.3f}")
    print(f"- Deduction Ratio vs Compliance Score: {correlation_matrix.loc['DeductionRatio', 'Compliance_Score']:.3f}")
    
    # Industry-wise analysis
    print(f"\nIndustry-wise Risk Distribution:")
    industry_analysis = df.groupby('Industry').agg({
        'TotalRiskFlags': 'mean',
        'Compliance_Score': 'mean',
        'DeductionRatio': 'mean'
    }).round(2)
    print(industry_analysis)
    
    # Validate realistic ranges
    anomalies = []
    if df['DeductionRatio'].max() > 0.6:
        anomalies.append("Unrealistic deduction ratios detected")
    if df['CashTransactionRatio'].max() > 0.5:
        anomalies.append("Unrealistic cash transaction ratios detected")
    if len(df[df['Compliance_Score'] < 0]) > 0:
        anomalies.append("Invalid negative compliance scores detected")
    
    if anomalies:
        print(f"\nData Quality Issues:")
        for anomaly in anomalies:
            print(f"- {anomaly}")
    else:
        print(f"\n✅ Data quality validation passed!")

if __name__ == "__main__":
    # Generate the enhanced dataset
    df = generate_enhanced_tax_data()
    
    # Validate data quality
    validate_data_quality(df)
    
    # Display sample data
    print("\nSample records:")
    sample_cols = ['ClientName', 'Industry', 'Year', 'Turnover', 'DeductionRatio', 
                   'TotalRiskFlags', 'Compliance_Score', 'Documentation_Score']
    print(df[sample_cols].head(10))
    
    # Save main dataset
    filename = "enhanced_synthetic_tax_data.csv"
    df.to_csv(filename, index=False)
    print(f"\nEnhanced dataset saved as '{filename}'")
    
    # Generate client profiles summary
    client_summary = df.groupby('ClientID').agg({
        'ClientName': 'first',
        'Industry': 'first',
        'EntityType': 'first',
        'GrowthPattern': 'first',
        'BaseSize': 'first',
        'RiskTendency': 'first',
        'Management_Quality': 'first',
        'Tax_Planning_Sophistication': 'first',
        'TotalRiskFlags': 'mean',
        'Compliance_Score': 'mean',
        'Turnover': 'mean',
        'DeductionRatio': 'mean'
    }).round(3)
    
    profiles_filename = "client_profiles_summary.csv"
    client_summary.to_csv(profiles_filename)
    print(f"Client profiles saved as '{profiles_filename}'")
    
    # Generate detailed analysis
    print(f"\n" + "="*60)
    print("ENHANCED DATASET ANALYSIS")
    print("="*60)
    
    print(f"\nBasic Statistics:")
    print(f"- Total records: {len(df):,}")
    print(f"- Unique clients: {df['ClientID'].nunique()}")
    print(f"- Years covered: {sorted(df['Year'].unique())}")
    print(f"- Industries: {len(df['Industry'].unique())}")
    
    print(f"\nFinancial Overview:")
    print(f"- Total business turnover: ₹{df['Turnover'].sum()/10**7:.1f} Cr")
    print(f"- Average turnover per client: ₹{df['Turnover'].mean()/10**5:.1f} L")
    print(f"- Average deduction ratio: {df['DeductionRatio'].mean():.3f}")
    
    print(f"\nCompliance Analysis:")
    print(f"- Average compliance score: {df['Compliance_Score'].mean():.1f}")
    print(f"- High compliance (>80): {len(df[df['Compliance_Score'] > 80]):,} ({len(df[df['Compliance_Score'] > 80])/len(df)*100:.1f}%)")
    print(f"- Low compliance (<50): {len(df[df['Compliance_Score'] < 50]):,} ({len(df[df['Compliance_Score'] < 50])/len(df)*100:.1f}%)")
    
    print(f"\nRisk Distribution:")
    risk_columns = [col for col in df.columns if col.startswith('Risk_')]
    for risk_col in risk_columns:
        risk_count = df[risk_col].sum()
        risk_pct = (risk_count / len(df)) * 100
        risk_name = risk_col.replace('Risk_', '').replace('_', ' ')
        print(f"- {risk_name}: {risk_count:,} cases ({risk_pct:.1f}%)")
    
    print(f"\nIndustry Risk Profile:")
    industry_risk = df.groupby('Industry').agg({
        'TotalRiskFlags': 'mean',
        'Compliance_Score': 'mean',
        'Penalty_Amount': 'mean'
    }).round(2)
    print(industry_risk.sort_values('TotalRiskFlags', ascending=False))