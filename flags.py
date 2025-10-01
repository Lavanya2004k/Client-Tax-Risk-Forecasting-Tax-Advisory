import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

class EnhancedTaxTrendAnalyzer:
    """
    Enhanced Tax Trend Analysis and Risk Flagging System
    Implements proper statistical methods and domain-specific tax compliance logic
    """
    
    def __init__(self):
        self.industry_benchmarks = {}
        self.trend_analysis = {}
        self.risk_flags = {}
        self.statistical_models = {}
        
        # Indian tax compliance thresholds
        self.TAX_THRESHOLDS = {
            'audit_turnover_limit': 100000000,  # 10 crore
            'high_deduction_ratio': 0.30,
            'extreme_deduction_ratio': 0.45,
            'cash_transaction_limit': 0.20,
            'filing_delay_concern': 30,  # days
            'filing_delay_critical': 60,  # days
            'penalty_threshold': 50000,  # INR
            'growth_volatility_high': 50,  # %
            'compliance_score_poor': 60,
            'compliance_score_critical': 40
        }
        
    def load_data(self, dataset_path):
        """Load and validate tax data with comprehensive checks"""
        print("Loading and validating tax data...")
        
        try:
            df = pd.read_csv(dataset_path)
            print(f"Loaded {len(df)} records for {df['ClientID'].nunique()} unique clients")
            print(f"Years covered: {sorted(df['Year'].unique())}")
            
            # Validate data quality
            self._validate_data_quality(df)
            
            # Ensure proper data types
            numeric_columns = [
                'Turnover', 'DeductionsClaimed', 'SalaryExpense', 'Penalty_Amount',
                'Filing_Delay_Days', 'Compliance_Score', 'Documentation_Score',
                'CashTransactionRatio', 'DeductionRatio', 'TotalRiskFlags'
            ]
            
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                    # Handle negative values that shouldn't be negative
                    if col in ['Turnover', 'DeductionsClaimed', 'SalaryExpense']:
                        df[col] = df[col].abs()
            
            # Fill missing values with domain-appropriate defaults
            df['Penalty_Amount'] = df['Penalty_Amount'].fillna(0)
            df['Filing_Delay_Days'] = df['Filing_Delay_Days'].fillna(0)
            df['CashTransactionRatio'] = df['CashTransactionRatio'].fillna(0)
            
            # Calculate derived metrics if missing
            if 'DeductionRatio' not in df.columns and 'Turnover' in df.columns and 'DeductionsClaimed' in df.columns:
                df['DeductionRatio'] = np.where(df['Turnover'] > 0, 
                                               df['DeductionsClaimed'] / df['Turnover'], 0)
            
            return df.sort_values(['ClientID', 'Year'])
            
        except Exception as e:
            print(f"Error loading data: {e}")
            return None
    
    def _validate_data_quality(self, df):
        """Validate data quality and identify potential issues"""
        print("\nData Quality Validation:")
        
        # Check for required columns
        required_cols = ['ClientID', 'Year', 'Turnover', 'Industry']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"WARNING: Missing required columns: {missing_cols}")
        
        # Check for data consistency
        if 'Turnover' in df.columns:
            negative_turnover = len(df[df['Turnover'] < 0])
            zero_turnover = len(df[df['Turnover'] == 0])
            print(f"- Negative turnover records: {negative_turnover}")
            print(f"- Zero turnover records: {zero_turnover}")
        
        # Check for outliers
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in ['DeductionRatio', 'CashTransactionRatio']:
                outliers = len(df[df[col] > 1.0])  # Ratios shouldn't exceed 100%
                if outliers > 0:
                    print(f"WARNING: {outliers} records with {col} > 100%")
        
        print("Data validation complete.")
    
    def calculate_advanced_trends(self, df):
        """Calculate comprehensive trend analysis using statistical methods"""
        print("\n" + "="*60)
        print("ADVANCED TREND ANALYSIS")
        print("="*60)
        
        trend_results = []
        
        for client_id in df['ClientID'].unique():
            client_data = df[df['ClientID'] == client_id].sort_values('Year')
            
            if len(client_data) < 2:
                continue
                
            client_name = client_data['ClientName'].iloc[0] if 'ClientName' in client_data.columns else f"Client_{client_id}"
            industry = client_data['Industry'].iloc[0] if 'Industry' in client_data.columns else "Unknown"
            
            # 1. INCOME TREND ANALYSIS WITH STATISTICAL SIGNIFICANCE
            turnover_values = client_data['Turnover'].values
            years = client_data['Year'].values
            
            # Linear regression for trend
            if len(years) > 2:
                slope, intercept, r_value, p_value, std_err = stats.linregress(years, turnover_values)
                trend_significance = "Significant" if p_value < 0.05 else "Not Significant"
            else:
                slope, r_value, p_value, trend_significance = 0, 0, 1, "Insufficient Data"
            
            # Year-over-year growth analysis
            growth_rates = []
            for i in range(1, len(turnover_values)):
                if turnover_values[i-1] > 0:
                    growth_rate = ((turnover_values[i] - turnover_values[i-1]) / turnover_values[i-1]) * 100
                    growth_rates.append(growth_rate)
            
            avg_growth_rate = np.mean(growth_rates) if growth_rates else 0
            growth_volatility = np.std(growth_rates) if len(growth_rates) > 1 else 0
            
            # Classify income trend using domain knowledge
            income_trend = self._classify_income_trend(avg_growth_rate, growth_volatility, slope)
            
            # 2. DEDUCTION PATTERN ANALYSIS
            deduction_ratios = client_data['DeductionRatio'].values
            deduction_trend_slope = 0
            deduction_stability = "Stable"
            
            if len(deduction_ratios) > 2:
                deduction_trend_slope = np.polyfit(range(len(deduction_ratios)), deduction_ratios, 1)[0]
                deduction_volatility = np.std(deduction_ratios)
                
                if abs(deduction_trend_slope) > 0.02:
                    deduction_stability = "Increasing" if deduction_trend_slope > 0 else "Decreasing"
                elif deduction_volatility > 0.05:
                    deduction_stability = "Volatile"
            
            current_deduction_ratio = deduction_ratios[-1] if len(deduction_ratios) > 0 else 0
            
            # 3. COMPLIANCE TRAJECTORY
            compliance_scores = client_data['Compliance_Score'].values
            compliance_trend = "Stable"
            compliance_trajectory_score = 0
            
            if len(compliance_scores) > 1:
                compliance_changes = np.diff(compliance_scores)
                avg_compliance_change = np.mean(compliance_changes)
                
                if avg_compliance_change > 5:
                    compliance_trend = "Improving"
                elif avg_compliance_change < -5:
                    compliance_trend = "Deteriorating"
                
                compliance_trajectory_score = avg_compliance_change
            
            # 4. RISK EVOLUTION ANALYSIS
            risk_flags = client_data['TotalRiskFlags'].values
            risk_trend = "Stable"
            
            if len(risk_flags) > 1:
                risk_changes = np.diff(risk_flags)
                avg_risk_change = np.mean(risk_changes)
                
                if avg_risk_change > 0.5:
                    risk_trend = "Increasing"
                elif avg_risk_change < -0.5:
                    risk_trend = "Decreasing"
            
            # 5. FILING BEHAVIOR ANALYSIS
            filing_delays = client_data['Filing_Delay_Days'].values
            avg_delay = np.mean(filing_delays)
            delay_trend = np.polyfit(range(len(filing_delays)), filing_delays, 1)[0] if len(filing_delays) > 1 else 0
            
            filing_behavior = self._classify_filing_behavior(avg_delay, delay_trend)
            
            # Store comprehensive results
            trend_result = {
                'ClientID': client_id,
                'ClientName': client_name,
                'Industry': industry,
                'Years_Analyzed': len(client_data),
                'Data_Quality_Score': self._calculate_data_quality_score(client_data),
                
                # Income Analysis
                'Avg_Annual_Turnover': np.mean(turnover_values),
                'Income_Growth_Rate_%': round(avg_growth_rate, 2),
                'Income_Volatility_%': round(growth_volatility, 2),
                'Income_Trend_Slope': round(slope, 2),
                'Trend_R_Squared': round(r_value**2, 3),
                'Trend_P_Value': round(p_value, 3),
                'Income_Trend_Classification': income_trend,
                'Trend_Statistical_Significance': trend_significance,
                
                # Deduction Analysis
                'Current_Deduction_Ratio': round(current_deduction_ratio, 3),
                'Deduction_Trend_Slope': round(deduction_trend_slope, 4),
                'Deduction_Stability': deduction_stability,
                'Max_Deduction_Ratio': round(np.max(deduction_ratios), 3),
                'Min_Deduction_Ratio': round(np.min(deduction_ratios), 3),
                
                # Compliance Analysis
                'Current_Compliance_Score': compliance_scores[-1] if len(compliance_scores) > 0 else 0,
                'Compliance_Trend': compliance_trend,
                'Compliance_Trajectory_Score': round(compliance_trajectory_score, 2),
                'Min_Compliance_Score': round(np.min(compliance_scores), 1) if len(compliance_scores) > 0 else 0,
                
                # Risk Analysis
                'Current_Risk_Level': risk_flags[-1] if len(risk_flags) > 0 else 0,
                'Risk_Evolution_Trend': risk_trend,
                'Max_Risk_Flags': int(np.max(risk_flags)) if len(risk_flags) > 0 else 0,
                
                # Filing Behavior
                'Avg_Filing_Delay_Days': round(avg_delay, 1),
                'Filing_Delay_Trend': 'Improving' if delay_trend < -2 else ('Worsening' if delay_trend > 2 else 'Stable'),
                'Filing_Behavior_Classification': filing_behavior,
                'Max_Filing_Delay': int(np.max(filing_delays)) if len(filing_delays) > 0 else 0
            }
            
            trend_results.append(trend_result)
        
        trend_df = pd.DataFrame(trend_results)
        self.trend_analysis = trend_df
        
        # Print comprehensive summary
        self._print_trend_summary(trend_df)
        
        return trend_df
    
    def _classify_income_trend(self, avg_growth, volatility, slope):
        """Classify income trend using domain-specific logic"""
        if avg_growth > 20 and volatility < 30:
            return "Strong Consistent Growth"
        elif avg_growth > 10 and volatility < 50:
            return "Moderate Growth"
        elif avg_growth > -5 and avg_growth <= 5 and volatility < 20:
            return "Stable"
        elif volatility > 50:
            return "Highly Volatile"
        elif avg_growth < -10:
            return "Declining"
        elif avg_growth < -20:
            return "Severe Decline"
        else:
            return "Mixed Signals"
    
    def _classify_filing_behavior(self, avg_delay, delay_trend):
        """Classify filing behavior pattern"""
        if avg_delay <= 7:
            return "Excellent - Always On Time"
        elif avg_delay <= 15:
            return "Good - Minor Delays"
        elif avg_delay <= 30:
            return "Concerning - Regular Delays"
        elif avg_delay <= 60:
            return "Poor - Chronic Late Filing"
        else:
            return "Critical - Severe Non-Compliance"
    
    def _calculate_data_quality_score(self, client_data):
        """Calculate data quality score for the client"""
        score = 100
        
        # Penalize for missing key data
        if client_data['Turnover'].isna().any():
            score -= 20
        if client_data.get('DeductionRatio', pd.Series([0])).isna().any():
            score -= 15
        
        # Check for data consistency
        if (client_data['Turnover'] < 0).any():
            score -= 25
        
        return max(0, score)
    
    def create_intelligent_risk_flags(self, df, trend_df):
        """Create comprehensive risk flags using statistical and domain-based methods"""
        print("\n" + "="*60)
        print("INTELLIGENT RISK FLAG GENERATION")
        print("="*60)
        
        # Merge trend analysis with main data
        df_merged = df.merge(trend_df[['ClientID', 'Income_Growth_Rate_%', 'Income_Volatility_%', 
                                      'Current_Deduction_Ratio', 'Deduction_Stability',
                                      'Compliance_Trajectory_Score', 'Avg_Filing_Delay_Days']], 
                            on='ClientID', how='left')
        
        risk_results = []
        
        # Calculate industry benchmarks for relative risk assessment
        industry_benchmarks = self._calculate_industry_benchmarks(df)
        
        for _, row in df_merged.iterrows():
            client_flags = {
                'ClientID': row['ClientID'],
                'ClientName': row.get('ClientName', f"Client_{row['ClientID']}"),
                'Year': row['Year'],
                'Industry': row.get('Industry', 'Unknown'),
                'Turnover': row.get('Turnover', 0)
            }
            
            # Get industry benchmark for comparison
            industry_benchmark = industry_benchmarks.get(row.get('Industry', 'Unknown'), {})
            
            # FLAG 1: DEDUCTION RATIO ANALYSIS
            deduction_ratio = row.get('Current_Deduction_Ratio', row.get('DeductionRatio', 0))
            industry_avg_deduction = industry_benchmark.get('avg_deduction_ratio', 0.2)
            
            client_flags['Flag_High_Deduction_Ratio'] = int(
                deduction_ratio > self.TAX_THRESHOLDS['high_deduction_ratio']
            )
            client_flags['Flag_Extreme_Deduction_Ratio'] = int(
                deduction_ratio > self.TAX_THRESHOLDS['extreme_deduction_ratio']
            )
            client_flags['Flag_Deduction_Above_Industry_Norm'] = int(
                deduction_ratio > (industry_avg_deduction * 1.5)
            )
            
            # FLAG 2: INCOME PATTERN ANALYSIS
            growth_rate = row.get('Income_Growth_Rate_%', 0)
            volatility = row.get('Income_Volatility_%', 0)
            
            client_flags['Flag_Extreme_Income_Volatility'] = int(
                volatility > self.TAX_THRESHOLDS['growth_volatility_high']
            )
            client_flags['Flag_Unusual_Income_Spike'] = int(
                abs(growth_rate) > 100  # 100% growth or decline
            )
            client_flags['Flag_Declining_Business'] = int(
                growth_rate < -20 and volatility < 30  # Consistent decline
            )
            
            # FLAG 3: COMPLIANCE AND FILING ISSUES
            avg_delay = row.get('Avg_Filing_Delay_Days', row.get('Filing_Delay_Days', 0))
            compliance_score = row.get('Compliance_Score', 100)
            penalty_amount = row.get('Penalty_Amount', 0)
            
            client_flags['Flag_Chronic_Late_Filing'] = int(
                avg_delay > self.TAX_THRESHOLDS['filing_delay_concern']
            )
            client_flags['Flag_Critical_Filing_Delays'] = int(
                avg_delay > self.TAX_THRESHOLDS['filing_delay_critical']
            )
            client_flags['Flag_Poor_Compliance_Score'] = int(
                compliance_score < self.TAX_THRESHOLDS['compliance_score_poor']
            )
            client_flags['Flag_Critical_Compliance_Issues'] = int(
                compliance_score < self.TAX_THRESHOLDS['compliance_score_critical']
            )
            client_flags['Flag_Significant_Penalties'] = int(
                penalty_amount > self.TAX_THRESHOLDS['penalty_threshold']
            )
            
            # FLAG 4: CASH TRANSACTION RISKS
            cash_ratio = row.get('CashTransactionRatio', 0)
            client_flags['Flag_High_Cash_Transactions'] = int(
                cash_ratio > self.TAX_THRESHOLDS['cash_transaction_limit']
            )
            
            # FLAG 5: BUSINESS SIZE AND COMPLEXITY RISKS
            turnover = row.get('Turnover', 0)
            entity_type = row.get('EntityType', '')
            
            client_flags['Flag_Large_Business_Scrutiny'] = int(
                turnover > self.TAX_THRESHOLDS['audit_turnover_limit']
            )
            
            # FLAG 6: TREND-BASED RISK FLAGS
            deduction_stability = row.get('Deduction_Stability', 'Stable')
            compliance_trajectory = row.get('Compliance_Trajectory_Score', 0)
            
            client_flags['Flag_Increasing_Deduction_Aggressiveness'] = int(
                deduction_stability == 'Increasing' and deduction_ratio > 0.25
            )
            client_flags['Flag_Deteriorating_Compliance'] = int(
                compliance_trajectory < -10  # 10+ point decline
            )
            
            # FLAG 7: INDUSTRY-SPECIFIC RISK FLAGS
            industry = row.get('Industry', 'Unknown')
            high_risk_industries = ['Construction', 'Textiles', 'Retail', 'Real Estate']
            
            client_flags['Flag_High_Risk_Industry'] = int(industry in high_risk_industries)
            
            # Calculate composite risk scores
            basic_flags = sum([
                client_flags['Flag_High_Deduction_Ratio'],
                client_flags['Flag_Chronic_Late_Filing'],
                client_flags['Flag_Poor_Compliance_Score'],
                client_flags['Flag_High_Cash_Transactions']
            ])
            
            extreme_flags = sum([
                client_flags['Flag_Extreme_Deduction_Ratio'],
                client_flags['Flag_Critical_Filing_Delays'],
                client_flags['Flag_Critical_Compliance_Issues'],
                client_flags['Flag_Extreme_Income_Volatility']
            ])
            
            total_flags = sum([v for k, v in client_flags.items() if k.startswith('Flag_')])
            
            # Overall risk assessment
            risk_score = (basic_flags * 10) + (extreme_flags * 20) + (total_flags * 5)
            risk_score = min(100, risk_score)
            
            client_flags['Total_Risk_Flags'] = total_flags
            client_flags['Basic_Risk_Score'] = basic_flags
            client_flags['Extreme_Risk_Score'] = extreme_flags
            client_flags['Overall_Risk_Score'] = round(risk_score, 1)
            
            # Risk level classification
            if risk_score >= 80:
                risk_level = 'Critical'
            elif risk_score >= 60:
                risk_level = 'High'
            elif risk_score >= 40:
                risk_level = 'Medium'
            else:
                risk_level = 'Low'
            
            client_flags['Risk_Level'] = risk_level
            
            # Risk priority (for audit selection)
            priority_score = (
                client_flags['Flag_Extreme_Deduction_Ratio'] * 25 +
                client_flags['Flag_Large_Business_Scrutiny'] * 20 +
                client_flags['Flag_Critical_Compliance_Issues'] * 30 +
                client_flags['Flag_Significant_Penalties'] * 15 +
                client_flags['Flag_Deteriorating_Compliance'] * 10
            )
            
            client_flags['Audit_Priority_Score'] = min(100, priority_score)
            
            risk_results.append(client_flags)
        
        risk_df = pd.DataFrame(risk_results)
        self.risk_flags = risk_df
        
        # Print detailed risk summary
        self._print_risk_summary(risk_df)
        
        return risk_df
    
    def _calculate_industry_benchmarks(self, df):
        """Calculate industry-specific benchmarks for relative risk assessment"""
        benchmarks = {}
        
        for industry in df['Industry'].unique():
            if pd.isna(industry):
                continue
                
            industry_data = df[df['Industry'] == industry]
            
            benchmarks[industry] = {
                'avg_deduction_ratio': industry_data['DeductionRatio'].mean(),
                'avg_compliance_score': industry_data['Compliance_Score'].mean(),
                'avg_filing_delay': industry_data['Filing_Delay_Days'].mean(),
                'avg_penalty': industry_data['Penalty_Amount'].mean(),
                'client_count': len(industry_data)
            }
        
        return benchmarks
    
    def advanced_outlier_detection(self, df, trend_df):
        """Advanced outlier detection using statistical methods"""
        print("\n" + "="*60)
        print("ADVANCED OUTLIER DETECTION")
        print("="*60)
        
        # Merge datasets
        analysis_df = df.merge(trend_df[['ClientID', 'Income_Growth_Rate_%', 'Current_Deduction_Ratio']], 
                              on='ClientID', how='left')
        
        outlier_results = []
        
        # Features for outlier detection
        feature_cols = ['DeductionRatio', 'CashTransactionRatio', 'Filing_Delay_Days', 
                       'Penalty_Amount', 'Income_Growth_Rate_%']
        
        # Prepare features
        features = analysis_df[feature_cols].fillna(0)
        
        # Scale features for outlier detection
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Use Isolation Forest for outlier detection
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        outlier_labels = iso_forest.fit_predict(features_scaled)
        
        analysis_df['Isolation_Forest_Outlier'] = (outlier_labels == -1).astype(int)
        
        # Statistical outlier detection (Z-score method)
        for col in feature_cols:
            if col in analysis_df.columns:
                z_scores = np.abs(stats.zscore(analysis_df[col], nan_policy='omit'))
                analysis_df[f'{col}_ZScore_Outlier'] = (z_scores > 3).astype(int)
        
        # Industry-based outlier detection
        for industry in analysis_df['Industry'].unique():
            if pd.isna(industry):
                continue
                
            industry_mask = analysis_df['Industry'] == industry
            industry_data = analysis_df[industry_mask]
            
            for col in ['DeductionRatio', 'CashTransactionRatio']:
                if col in industry_data.columns and len(industry_data) > 10:
                    q75 = industry_data[col].quantile(0.75)
                    q25 = industry_data[col].quantile(0.25)
                    iqr = q75 - q25
                    
                    lower_bound = q25 - 1.5 * iqr
                    upper_bound = q75 + 1.5 * iqr
                    
                    industry_outliers = (industry_data[col] < lower_bound) | (industry_data[col] > upper_bound)
                    analysis_df.loc[industry_mask, f'{col}_Industry_Outlier'] = industry_outliers.astype(int)
        
        # Summarize outlier detection
        outlier_cols = [col for col in analysis_df.columns if 'Outlier' in col]
        analysis_df['Total_Outlier_Flags'] = analysis_df[outlier_cols].sum(axis=1)
        
        # Classification
        analysis_df['Outlier_Classification'] = analysis_df['Total_Outlier_Flags'].apply(
            lambda x: 'Extreme Outlier' if x >= 4 else 
                     ('Moderate Outlier' if x >= 2 else 
                      ('Minor Outlier' if x >= 1 else 'Normal'))
        )
        
        print(f"Outlier Detection Summary:")
        print(analysis_df['Outlier_Classification'].value_counts())
        
        # Show top outliers
        extreme_outliers = analysis_df[analysis_df['Total_Outlier_Flags'] >= 3].nlargest(10, 'Total_Outlier_Flags')
        if len(extreme_outliers) > 0:
            print(f"\nTop Outliers:")
            print(extreme_outliers[['ClientName', 'Industry', 'Total_Outlier_Flags', 'DeductionRatio', 
                                   'CashTransactionRatio', 'Filing_Delay_Days']].to_string(index=False))
        
        return analysis_df
    
    def _print_trend_summary(self, trend_df):
        """Print comprehensive trend analysis summary"""
        print(f"\nTrend Analysis Summary ({len(trend_df)} clients analyzed):")
        
        print(f"\nIncome Trends:")
        income_trends = trend_df['Income_Trend_Classification'].value_counts()
        for trend, count in income_trends.items():
            print(f"  {trend}: {count} clients")
        
        print(f"\nStatistically Significant Trends:")
        significant_trends = len(trend_df[trend_df['Trend_Statistical_Significance'] == 'Significant'])
        print(f"  {significant_trends}/{len(trend_df)} clients show statistically significant income trends")
        
        print(f"\nCompliance Trajectory:")
        compliance_trends = trend_df['Compliance_Trend'].value_counts()
        for trend, count in compliance_trends.items():
            print(f"  {trend}: {count} clients")
        
        print(f"\nTop Growth Performers:")
        top_growth = trend_df.nlargest(5, 'Income_Growth_Rate_%')[['ClientName', 'Income_Growth_Rate_%', 'Industry']]
        print(top_growth.to_string(index=False))
        
        print(f"\nHighest Risk - Declining Performance:")
        declining = trend_df.nsmallest(5, 'Income_Growth_Rate_%')[['ClientName', 'Income_Growth_Rate_%', 'Compliance_Trend']]
        print(declining.to_string(index=False))
    
    def _print_risk_summary(self, risk_df):
        """Print comprehensive risk flag summary"""
        print(f"\nRisk Flag Analysis Summary:")
        
        # Overall risk distribution
        print(f"\nRisk Level Distribution:")
        risk_levels = risk_df['Risk_Level'].value_counts()
        for level, count in risk_levels.items():
            print(f"  {level}: {count} clients")
        
        # Individual flag analysis
        flag_cols = [col for col in risk_df.columns if col.startswith('Flag_')]
        print(f"\nIndividual Risk Flags:")
        
        for flag_col in flag_cols:
            flag_count = risk_df[flag_col].sum()
            flag_pct = (flag_count / len(risk_df)) * 100
            flag_name = flag_col.replace('Flag_', '').replace('_', ' ')
            print(f"  {flag_name}: {flag_count} clients ({flag_pct:.1f}%)")
        
        # High-priority audit candidates
        print(f"\nTop 10 Audit Priority Clients:")
        audit_priorities = risk_df.nlargest(10, 'Audit_Priority_Score')[
            ['ClientName', 'Industry', 'Risk_Level', 'Audit_Priority_Score', 'Total_Risk_Flags']
        ]
        print(audit_priorities.to_string(index=False))
    
    def generate_industry_risk_benchmarks(self, df, risk_df):
        """Generate comprehensive industry risk benchmarks"""
        print("\n" + "="*60)
        print("INDUSTRY RISK BENCHMARKING")
        print("="*60)
        
        # Merge risk data with main dataset
        merged_df = df.merge(risk_df[['ClientID', 'Year', 'Risk_Level', 'Overall_Risk_Score', 'Total_Risk_Flags']], 
                            on=['ClientID', 'Year'], how='left')
        
        # Calculate industry benchmarks
        industry_analysis = merged_df.groupby('Industry').agg({
            'ClientID': 'nunique',
            'DeductionRatio': ['mean', 'median', 'std'],
            'CashTransactionRatio': ['mean', 'median', 'std'],
            'Filing_Delay_Days': ['mean', 'median', 'std'],
            'Penalty_Amount': ['mean', 'median', 'sum'],
            'Compliance_Score': ['mean', 'median', 'std'],
            'Overall_Risk_Score': ['mean', 'median', 'std'],
            'Total_Risk_Flags': ['mean', 'median', 'std'],
            'Turnover': ['mean', 'median', 'std']
        }).round(3)
        
        # Flatten column names
        industry_analysis.columns = ['_'.join(col).strip() for col in industry_analysis.columns]
        industry_analysis = industry_analysis.reset_index()
        
        # Calculate risk rankings
        industry_analysis['Risk_Rank'] = industry_analysis['Overall_Risk_Score_mean'].rank(ascending=False)
        industry_analysis['Compliance_Rank'] = industry_analysis['Compliance_Score_mean'].rank(ascending=True)
        
        print("Industry Risk Benchmarks:")
        display_cols = ['Industry', 'ClientID_nunique', 'DeductionRatio_mean', 'Overall_Risk_Score_mean', 
                       'Compliance_Score_mean', 'Risk_Rank']
        print(industry_analysis[display_cols].sort_values('Risk_Rank').to_string(index=False))
        
        # Industry risk insights
        print(f"\nIndustry Risk Insights:")
        highest_risk = industry_analysis.loc[industry_analysis['Overall_Risk_Score_mean'].idxmax()]
        lowest_risk = industry_analysis.loc[industry_analysis['Overall_Risk_Score_mean'].idxmin()]
        
        print(f"Highest Risk Industry: {highest_risk['Industry']} (Score: {highest_risk['Overall_Risk_Score_mean']:.1f})")
        print(f"Lowest Risk Industry: {lowest_risk['Industry']} (Score: {lowest_risk['Overall_Risk_Score_mean']:.1f})")
        
        return industry_analysis
    
    def save_comprehensive_results(self, output_prefix="enhanced_tax_analysis"):
        """Save all analysis results with comprehensive data"""
        print(f"\nSaving comprehensive analysis results...")
        
        files_saved = []
        
        # Save trend analysis
        if hasattr(self, 'trend_analysis') and len(self.trend_analysis) > 0:
            filename = f"{output_prefix}_comprehensive_trends.csv"
            self.trend_analysis.to_csv(filename, index=False)
            files_saved.append(filename)
            print(f" Comprehensive trends saved: {filename}")
        
        # Save risk flags
        if hasattr(self, 'risk_flags') and len(self.risk_flags) > 0:
            filename = f"{output_prefix}_intelligent_risk_flags.csv"
            self.risk_flags.to_csv(filename, index=False)
            files_saved.append(filename)
            print(f" Risk flags saved: {filename}")
        
        # Save industry benchmarks
        if hasattr(self, 'industry_benchmarks') and len(self.industry_benchmarks) > 0:
            filename = f"{output_prefix}_industry_benchmarks.csv"
            self.industry_benchmarks.to_csv(filename, index=False)
            files_saved.append(filename)
            print(f" Industry benchmarks saved: {filename}")
        
        return files_saved
    
    def generate_executive_summary(self):
        """Generate executive summary of the analysis"""
        print("\n" + "="*80)
        print("EXECUTIVE SUMMARY - TAX RISK ANALYSIS")
        print("="*80)
        
        if not hasattr(self, 'trend_analysis') or not hasattr(self, 'risk_flags'):
            print("Analysis not complete. Please run full analysis first.")
            return
        
        trend_df = self.trend_analysis
        risk_df = self.risk_flags
        
        print(f"\nANALYSIS SCOPE:")
        print(f"- Total clients analyzed: {len(trend_df):,}")
        print(f"- Industries covered: {trend_df['Industry'].nunique()}")
        print(f"- Average analysis period: {trend_df['Years_Analyzed'].mean():.1f} years")
        
        print(f"\nKEY FINDINGS:")
        
        # Risk distribution
        critical_risk = len(risk_df[risk_df['Risk_Level'] == 'Critical'])
        high_risk = len(risk_df[risk_df['Risk_Level'] == 'High'])
        total_high_priority = critical_risk + high_risk
        
        print(f"- High-priority risk clients: {total_high_priority:,} ({(total_high_priority/len(risk_df)*100):.1f}%)")
        print(f"  - Critical risk: {critical_risk:,}")
        print(f"  - High risk: {high_risk:,}")
        
        # Compliance trends
        improving_compliance = len(trend_df[trend_df['Compliance_Trend'] == 'Improving'])
        deteriorating_compliance = len(trend_df[trend_df['Compliance_Trend'] == 'Deteriorating'])
        
        print(f"- Compliance trajectory:")
        print(f"  - Improving: {improving_compliance:,} clients")
        print(f"  - Deteriorating: {deteriorating_compliance:,} clients")
        
        # Business performance
        strong_growth = len(trend_df[trend_df['Income_Trend_Classification'] == 'Strong Consistent Growth'])
        declining = len(trend_df[trend_df['Income_Trend_Classification'].isin(['Declining', 'Severe Decline'])])
        
        print(f"- Business performance:")
        print(f"  - Strong growth: {strong_growth:,} clients")
        print(f"  - Declining performance: {declining:,} clients")
        
        # Top risk factors
        print(f"\nTOP RISK FACTORS:")
        flag_cols = [col for col in risk_df.columns if col.startswith('Flag_')]
        flag_summary = {}
        
        for flag_col in flag_cols:
            flag_count = risk_df[flag_col].sum()
            if flag_count > 0:
                flag_name = flag_col.replace('Flag_', '').replace('_', ' ')
                flag_summary[flag_name] = flag_count
        
        # Show top 5 risk factors
        top_risks = sorted(flag_summary.items(), key=lambda x: x[1], reverse=True)[:5]
        for i, (risk_name, count) in enumerate(top_risks, 1):
            print(f"{i}. {risk_name}: {count:,} clients")
        
        print(f"\nRECOMMENDATIONS:")
        print(f"1. Prioritize audit of {critical_risk:,} critical risk clients")
        print(f"2. Implement monitoring for {deteriorating_compliance:,} clients with deteriorating compliance")
        print(f"3. Focus on {top_risks[0][0].lower()} - affects {top_risks[0][1]:,} clients")
        
        return {
            'total_clients': len(trend_df),
            'critical_risk_count': critical_risk,
            'high_risk_count': high_risk,
            'top_risk_factors': dict(top_risks),
            'improving_compliance': improving_compliance,
            'deteriorating_compliance': deteriorating_compliance
        }


def main():
    """Main execution function with enhanced analysis"""
    print("ENHANCED TAX TREND ANALYSIS & RISK ASSESSMENT SYSTEM")
    print("="*70)
    print("Features:")
    print("- Statistical trend analysis with significance testing")
    print("- Intelligent risk flag generation using domain knowledge")
    print("- Advanced outlier detection with multiple methods")
    print("- Comprehensive industry benchmarking")
    print("- Executive summary and recommendations")
    print("="*70)
    
    # Initialize enhanced analyzer
    analyzer = EnhancedTaxTrendAnalyzer()
    
    # Dataset path
    dataset_path = "enhanced_synthetic_tax_data.csv"
    
    try:
        # Load and validate data
        print("\n1. Loading and validating dataset...")
        df = analyzer.load_data(dataset_path)
        if df is None:
            return None
        
        # Calculate advanced trends
        print("\n2. Performing advanced trend analysis...")
        trend_df = analyzer.calculate_advanced_trends(df)
        
        # Create intelligent risk flags
        print("\n3. Generating intelligent risk flags...")
        risk_df = analyzer.create_intelligent_risk_flags(df, trend_df)
        
        # Advanced outlier detection
        print("\n4. Performing advanced outlier detection...")
        outlier_df = analyzer.advanced_outlier_detection(df, trend_df)
        
        # Industry risk benchmarking
        print("\n5. Generating industry risk benchmarks...")
        industry_benchmarks = analyzer.generate_industry_risk_benchmarks(df, risk_df)
        analyzer.industry_benchmarks = industry_benchmarks
        
        # Generate executive summary
        print("\n6. Generating executive summary...")
        summary = analyzer.generate_executive_summary()
        
        # Save results
        print("\n7. Saving comprehensive results...")
        saved_files = analyzer.save_comprehensive_results("enhanced_tax_analysis")
        
        print(f"\n" + "="*70)
        print("ENHANCED ANALYSIS COMPLETE!")
        print(f"Files created: {', '.join(saved_files)}")
        print("="*70)
        
        return analyzer, trend_df, risk_df, industry_benchmarks, summary
        
    except FileNotFoundError:
        print(f"Error: Dataset file not found: {dataset_path}")
        print("Please ensure the enhanced synthetic tax data file exists.")
        return None
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()