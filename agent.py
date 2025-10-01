import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, r2_score, mean_squared_error, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class EnhancedDataCollectionAgent:
    """
    Enhanced Data Collection Agent with advanced validation and cleaning
    """
    
    def __init__(self):
        self.raw_data = None
        self.clean_data = None
        self.validation_results = {}
        self.encoders = {}
        self.data_quality_score = 0
        
    def load_data(self, file_path):
        """Load data with comprehensive error handling and validation"""
        try:
            self.raw_data = pd.read_csv(file_path)
            print(f"   Data loaded successfully: {self.raw_data.shape}")
            print(f"   Records: {len(self.raw_data):,}")
            print(f"   Columns: {len(self.raw_data.columns)}")
            print(f"   Date range: {self.raw_data['Year'].min()} - {self.raw_data['Year'].max()}")
            return True
        except FileNotFoundError:
            print(f"❌ File not found: {file_path}")
            return False
        except Exception as e:
            print(f"❌ Error loading data: {str(e)}")
            return False
    
    def comprehensive_data_validation(self):
        """Enhanced data quality assessment with compliance checks"""
        if self.raw_data is None:
            print("❌ No data loaded for validation")
            return False
        
        print("🔍 Performing comprehensive data validation...")
        
        # Basic validation metrics
        self.validation_results = {
            'total_records': len(self.raw_data),
            'total_columns': len(self.raw_data.columns),
            'missing_values': self.raw_data.isnull().sum().sum(),
            'duplicate_rows': self.raw_data.duplicated().sum(),
            'memory_usage_mb': self.raw_data.memory_usage(deep=True).sum() / 1024**2
        }
        
        # Data quality checks
        quality_checks = {
            'completeness': (1 - self.validation_results['missing_values'] / (len(self.raw_data) * len(self.raw_data.columns))) * 100,
            'uniqueness': (1 - self.validation_results['duplicate_rows'] / len(self.raw_data)) * 100,
            'consistency': self._check_data_consistency(),
            'validity': self._check_data_validity()
        }
        
        self.data_quality_score = np.mean(list(quality_checks.values()))
        
        print(f"📊 Data Quality Assessment:")
        print(f"   Total Records: {self.validation_results['total_records']:,}")
        print(f"   Missing Values: {self.validation_results['missing_values']:,}")
        print(f"   Duplicate Rows: {self.validation_results['duplicate_rows']:,}")
        print(f"   Data Quality Score: {self.data_quality_score:.1f}%")
        
        for check_name, score in quality_checks.items():
            print(f"   {check_name.title()}: {score:.1f}%")
        
        # Business rule validation
        business_rule_violations = self._validate_business_rules()
        
        if business_rule_violations > 0:
            print(f"⚠️ Business rule violations: {business_rule_violations}")
        
        return self.data_quality_score > 70  # Pass if quality > 70%
    
    def _check_data_consistency(self):
        """Check for data consistency issues"""
        consistency_score = 100
        
        # Check for negative values where they shouldn't exist
        negative_checks = ['Turnover', 'DeductionsClaimed', 'SalaryExpense']
        for col in negative_checks:
            if col in self.raw_data.columns:
                negative_count = (self.raw_data[col] < 0).sum()
                if negative_count > 0:
                    consistency_score -= 10
                    print(f"   ⚠️ Negative values in {col}: {negative_count}")
        
        # Check deduction ratio reasonableness
        if 'DeductionRatio' in self.raw_data.columns:
            unreasonable_deductions = (self.raw_data['DeductionRatio'] > 1.0).sum()
            if unreasonable_deductions > 0:
                consistency_score -= 15
                print(f"   ⚠️ Unreasonable deduction ratios (>100%): {unreasonable_deductions}")
        
        return max(0, consistency_score)
    
    def _check_data_validity(self):
        """Check for valid data ranges and formats"""
        validity_score = 100
        
        # Year validation
        if 'Year' in self.raw_data.columns:
            invalid_years = ((self.raw_data['Year'] < 2015) | (self.raw_data['Year'] > 2025)).sum()
            if invalid_years > 0:
                validity_score -= 10
                print(f"   ⚠️ Invalid years: {invalid_years}")
        
        # Compliance score validation
        if 'Compliance_Score' in self.raw_data.columns:
            invalid_compliance = ((self.raw_data['Compliance_Score'] < 0) | 
                                 (self.raw_data['Compliance_Score'] > 100)).sum()
            if invalid_compliance > 0:
                validity_score -= 15
                print(f"   ⚠️ Invalid compliance scores: {invalid_compliance}")
        
        return max(0, validity_score)
    
    def _validate_business_rules(self):
        """Validate tax-specific business rules"""
        violations = 0
        
        # Rule 1: TDS should not exceed salary expense
        if all(col in self.raw_data.columns for col in ['TDS_Deducted', 'SalaryExpense']):
            tds_violations = (self.raw_data['TDS_Deducted'] > self.raw_data['SalaryExpense']).sum()
            violations += tds_violations
            if tds_violations > 0:
                print(f"   ⚠️ TDS > Salary violations: {tds_violations}")
        
        # Rule 2: Cash transaction ratio should be reasonable
        if 'CashTransactionRatio' in self.raw_data.columns:
            excessive_cash = (self.raw_data['CashTransactionRatio'] > 0.5).sum()
            violations += excessive_cash
            if excessive_cash > 0:
                print(f"   ⚠️ Excessive cash ratio: {excessive_cash}")
        
        # Rule 3: Total risk flags should be reasonable
        if 'TotalRiskFlags' in self.raw_data.columns:
            excessive_risks = (self.raw_data['TotalRiskFlags'] > 8).sum()
            violations += excessive_risks
            if excessive_risks > 0:
                print(f"   ⚠️ Excessive risk flags: {excessive_risks}")
        
        return violations
    
    def intelligent_data_cleaning(self):
        """Advanced data cleaning with domain knowledge"""
        if self.raw_data is None:
            print("❌ No data available for cleaning")
            return None
        
        print("🧹 Starting intelligent data cleaning...")
        df = self.raw_data.copy()
        
        # 1. Handle missing values with business logic
        print("   Handling missing values...")
        
        # Sort by client and year for time-based operations
        df = df.sort_values(['ClientID', 'Year'])
        
        # Forward/backward fill for time series
        time_series_cols = ['Turnover', 'DeductionsClaimed', 'Compliance_Score']
        for col in time_series_cols:
            if col in df.columns:
                df[col] = df.groupby('ClientID')[col].fillna(method='ffill').fillna(method='bfill')
        
        # Industry-specific imputation for missing values
        categorical_cols = ['Industry', 'EntityType', 'GrowthPattern', 'BaseSize']
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])
        
        # Numeric imputation with business rules
        if 'Management_Quality' in df.columns:
            df['Management_Quality'] = df['Management_Quality'].fillna(
                df.groupby('Industry')['Management_Quality'].transform('median')
            )
        
        # 2. Fix data inconsistencies
        print("   Fixing data inconsistencies...")
        
        # Cap unreasonable values
        if 'DeductionRatio' in df.columns:
            df['DeductionRatio'] = df['DeductionRatio'].clip(0, 0.8)  # Cap at 80%
        
        if 'CashTransactionRatio' in df.columns:
            df['CashTransactionRatio'] = df['CashTransactionRatio'].clip(0, 0.5)  # Cap at 50%
        
        # 3. Advanced feature engineering
        print("   Creating advanced features...")
        
        # Risk momentum indicators
        risk_cols = [col for col in df.columns if col.startswith('Risk_')]
        if risk_cols:
            for col in risk_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            df['TotalRiskFlags'] = df[risk_cols].sum(axis=1)
        
        # Business performance indicators
        df['Revenue_Growth'] = df.groupby('ClientID')['Turnover'].pct_change()
        df['Risk_Trajectory'] = df.groupby('ClientID')['TotalRiskFlags'].diff()
        df['Compliance_Trend'] = df.groupby('ClientID')['Compliance_Score'].diff()
        
        # Industry risk benchmarking
        industry_benchmarks = df.groupby('Industry').agg({
            'DeductionRatio': 'median',
            'TotalRiskFlags': 'median',
            'Compliance_Score': 'median'
        })
        
        df = df.merge(industry_benchmarks, left_on='Industry', right_index=True, 
                     suffixes=('', '_Industry_Benchmark'))
        
        # Relative risk indicators
        df['Deduction_Risk_Score'] = (df['DeductionRatio'] / df['DeductionRatio_Industry_Benchmark']).fillna(1)
        df['Relative_Risk_Level'] = (df['TotalRiskFlags'] / df['TotalRiskFlags_Industry_Benchmark']).fillna(1)
        
        # 4. Encode categorical variables with proper handling
        print("   Encoding categorical variables...")
        
        categorical_cols = ['Industry', 'EntityType', 'GrowthPattern', 'BaseSize']
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
        
        # 5. Create prediction targets
        print("   Creating prediction targets...")
        
        # Next year risk prediction
        df['NextYear_RiskFlags'] = df.groupby('ClientID')['TotalRiskFlags'].shift(-1)
        df['NextYear_HighRisk'] = (df['NextYear_RiskFlags'] > 2).astype(int)
        
        # Audit risk target based on multiple factors
        audit_risk_conditions = [
            df['TotalRiskFlags'] >= 3,
            df['DeductionRatio'] > 0.25,
            df['Filing_Delay_Days'] > 30,
            df['Penalty_Amount'] > 10000,
            df['Compliance_Score'] < 60
        ]
        
        audit_risk_score = sum(audit_risk_conditions)
        df['High_Audit_Risk'] = (audit_risk_score >= 2).astype(int)
        
        # 6. Final data quality assurance
        print("   Final quality assurance...")
        
        # Remove rows with critical missing data
        critical_cols = ['ClientID', 'Year', 'Turnover']
        df = df.dropna(subset=critical_cols)
        
        # Handle remaining missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        
        self.clean_data = df
        
        print(f"✅ Data cleaning completed")
        print(f"   Clean dataset shape: {df.shape}")
        print(f"   Quality improvement: {len(df)/len(self.raw_data)*100:.1f}% of original data retained")
        
        return df
    
    def get_model_features(self):
        """Return optimized feature set for modeling"""
        if self.clean_data is None:
            return []
        
        # Core financial features
        core_features = [
            'DeductionRatio', 'TotalRiskFlags', 'Filing_Delay_Days', 'Compliance_Score',
            'CashTransactionRatio', 'Revenue_Growth', 'Risk_Trajectory', 'Compliance_Trend',
            'Deduction_Risk_Score', 'Relative_Risk_Level'
        ]
        
        # Add management and planning features if available
        optional_features = ['Management_Quality', 'Tax_Planning_Sophistication', 
                           'Documentation_Score', 'Penalty_Amount']
        
        # Add encoded categorical features
        encoded_features = [col for col in self.clean_data.columns if col.endswith('_encoded')]
        
        # Combine all features that exist in the data
        all_features = core_features + optional_features + encoded_features
        available_features = [col for col in all_features if col in self.clean_data.columns]
        
        return available_features


class EnhancedRiskForecastingAgent:
    """
    Enhanced Risk Forecasting Agent with advanced ML models and interpretability
    """
    
    def __init__(self):
        self.models = {}
        self.model_performance = {}
        self.feature_importance = {}
        self.scaler = StandardScaler()
        self.is_trained = False
        self.prediction_confidence = {}
        
    def train_advanced_models(self, clean_data, feature_columns):
        """Train ensemble of advanced ML models for risk prediction"""
        if clean_data is None or len(feature_columns) == 0:
            print("❌ No data or features available for modeling")
            return False
        
        print("🤖 Training advanced ML models...")
        
        # Prepare features and targets
        X = clean_data[feature_columns].fillna(0)
        
        # Replace infinite values
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        # Multiple prediction targets
        targets = {
            'current_audit_risk': clean_data.get('High_Audit_Risk', pd.Series([0]*len(clean_data))),
            'next_year_risk': clean_data.get('NextYear_HighRisk', pd.Series([0]*len(clean_data))),
            'penalty_risk': clean_data.get('Penalty_Amount', pd.Series([0]*len(clean_data)))
        }
        
        print(f"   Features: {X.shape[1]} columns, {X.shape[0]} samples")
        
        model_results = {}
        
        # Train models for each target
        for target_name, y in targets.items():
            print(f"\n   Training models for {target_name}...")
            
            # Skip if insufficient data
            if len(y.dropna()) < 50:
                print(f"   ⚠️ Insufficient data for {target_name}")
                continue
            
            # Filter out missing target values
            valid_indices = ~y.isna()
            X_valid = X[valid_indices]
            y_valid = y[valid_indices]
            
            if len(y_valid.unique()) < 2 and target_name != 'penalty_risk':
                print(f"   ⚠️ Insufficient target diversity for {target_name}")
                continue
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_valid, y_valid, test_size=0.25, random_state=42,
                stratify=y_valid if target_name != 'penalty_risk' else None
            )
            
            if target_name == 'penalty_risk':
                # Regression for penalty amount
                model = RandomForestRegressor(
                    n_estimators=150, 
                    max_depth=12, 
                    random_state=42,
                    min_samples_split=10
                )
                
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                # Evaluate regression
                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                
                model_results[target_name] = {
                    'model': model,
                    'performance': {'r2': r2, 'rmse': rmse},
                    'type': 'regression'
                }
                
                print(f"     R² Score: {r2:.3f}, RMSE: {rmse:.0f}")
                
            else:
                # Classification for risk prediction
                model = RandomForestClassifier(
                    n_estimators=150, 
                    max_depth=12, 
                    random_state=42,
                    class_weight='balanced',
                    min_samples_split=10
                )
                
                model.fit(X_train, y_train)
                
                # Evaluate classification
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1] if len(model.classes_) > 1 else y_pred
                
                accuracy = model.score(X_test, y_test)
                auc = roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.5
                
                model_results[target_name] = {
                    'model': model,
                    'performance': {'accuracy': accuracy, 'auc': auc},
                    'type': 'classification'
                }
                
                print(f"     Accuracy: {accuracy:.3f}, AUC: {auc:.3f}")
            
            # Feature importance
            self.feature_importance[target_name] = dict(
                zip(feature_columns, model.feature_importances_)
            )
        
        # Store results
        self.models = {k: v['model'] for k, v in model_results.items()}
        self.model_performance = {k: v['performance'] for k, v in model_results.items()}
        
        self.is_trained = len(self.models) > 0
        
        if self.is_trained:
            print("✅ Advanced models trained successfully")
            self._print_feature_importance(feature_columns)
        else:
            print("❌ Model training failed")
        
        return self.is_trained
    
    def _print_feature_importance(self, feature_columns, top_n=10):
        """Print top feature importance across all models"""
        print(f"\n🔍 Top {top_n} Most Important Features Across All Models:")
        
        # Aggregate feature importance across models
        aggregated_importance = {}
        for feature in feature_columns:
            importance_sum = 0
            model_count = 0
            for model_name, importance_dict in self.feature_importance.items():
                if feature in importance_dict:
                    importance_sum += importance_dict[feature]
                    model_count += 1
            
            if model_count > 0:
                aggregated_importance[feature] = importance_sum / model_count
        
        # Sort and display
        sorted_features = sorted(aggregated_importance.items(), key=lambda x: x[1], reverse=True)
        
        for i, (feature, importance) in enumerate(sorted_features[:top_n], 1):
            print(f"   {i:2d}. {feature:<30} {importance:.4f}")
    
    def generate_risk_predictions(self, client_data, feature_columns):
        """Generate comprehensive risk predictions with confidence intervals"""
        if not self.is_trained:
            print("❌ Models not trained. Please run train_advanced_models() first.")
            return None
        
        # Prepare client features
        if isinstance(client_data, pd.Series):
            client_features = client_data[feature_columns].fillna(0).values.reshape(1, -1)
        else:
            client_features = client_data[feature_columns].fillna(0).values
        
        # Handle infinite values
        client_features = np.nan_to_num(client_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        predictions = {}
        
        # Generate predictions from all models
        for model_name, model in self.models.items():
            try:
                if hasattr(model, 'predict_proba'):
                    # Classification model
                    probabilities = model.predict_proba(client_features)[0]
                    if len(probabilities) > 1:
                        risk_probability = probabilities[1]  # Probability of high risk
                    else:
                        risk_probability = probabilities[0]
                    
                    predictions[f'{model_name}_probability'] = float(risk_probability)
                    predictions[f'{model_name}_prediction'] = 'High Risk' if risk_probability > 0.5 else 'Low Risk'
                
                else:
                    # Regression model
                    prediction = model.predict(client_features)[0]
                    predictions[f'{model_name}_prediction'] = float(max(0, prediction))
            
            except Exception as e:
                print(f"Error in {model_name} prediction: {e}")
                predictions[f'{model_name}_error'] = str(e)
        
        # Calculate confidence scores
        if 'current_audit_risk' in self.models:
            audit_model = self.models['current_audit_risk']
            # Use prediction variance across trees for confidence
            if hasattr(audit_model, 'estimators_'):
                tree_predictions = [tree.predict_proba(client_features)[0][1] 
                                  for tree in audit_model.estimators_]
                predictions['audit_risk_confidence'] = float(1 - np.std(tree_predictions))
        
        return predictions
    
    def batch_risk_assessment(self, clean_data, feature_columns):
        """Generate risk assessments for all clients"""
        if not self.is_trained:
            print("❌ Models not trained")
            return None
        
        print("🔮 Generating batch risk assessments...")
        
        # Get latest data for each client
        latest_data = clean_data.groupby('ClientID').last().reset_index()
        
        assessments = []
        for _, client_row in latest_data.iterrows():
            client_id = client_row['ClientID']
            client_name = client_row.get('ClientName', f'Client_{client_id}')
            
            # Generate predictions
            predictions = self.generate_risk_predictions(client_row, feature_columns)
            
            if predictions:
                assessment = {
                    'ClientID': client_id,
                    'ClientName': client_name,
                    'Industry': client_row.get('Industry', 'Unknown'),
                    'Current_Year': client_row.get('Year', 2023),
                    'Turnover': client_row.get('Turnover', 0),
                    'Current_Risk_Flags': client_row.get('TotalRiskFlags', 0),
                    'Current_Compliance_Score': client_row.get('Compliance_Score', 50),
                }
                
                # Add all predictions
                assessment.update(predictions)
                assessments.append(assessment)
        
        assessments_df = pd.DataFrame(assessments)
        print(f"✅ Generated assessments for {len(assessments_df)} clients")
        
        return assessments_df


class EnhancedAdvisoryAgent:
    """
    Enhanced Tax Advisory Agent with advanced analytics and recommendation engine
    """
    
    def __init__(self):
        self.insights = {}
        self.recommendations = {}
        self.risk_analytics = {}
        
    def analyze_portfolio_risk(self, assessments_df, clean_data):
        """Comprehensive portfolio-level risk analysis"""
        if assessments_df is None or len(assessments_df) == 0:
            print("❌ No assessment data available")
            return False
        
        print("📊 Analyzing portfolio-level risks...")
        
        # Portfolio overview
        total_clients = len(assessments_df)
        total_portfolio_value = assessments_df['Turnover'].sum()
        
        # Risk distribution analysis
        risk_distribution = {}
        
        # Current audit risk analysis
        if 'current_audit_risk_probability' in assessments_df.columns:
            high_audit_risk = (assessments_df['current_audit_risk_probability'] > 0.5).sum()
            critical_audit_risk = (assessments_df['current_audit_risk_probability'] > 0.8).sum()
            
            risk_distribution['audit_risk'] = {
                'high_risk_count': int(high_audit_risk),
                'critical_risk_count': int(critical_audit_risk),
                'high_risk_percentage': float(high_audit_risk / total_clients * 100),
                'portfolio_value_at_risk': float(assessments_df[
                    assessments_df['current_audit_risk_probability'] > 0.5]['Turnover'].sum())
            }
        
        # Next year risk analysis
        if 'next_year_risk_probability' in assessments_df.columns:
            next_year_high_risk = (assessments_df['next_year_risk_probability'] > 0.5).sum()
            
            risk_distribution['next_year_risk'] = {
                'projected_high_risk': int(next_year_high_risk),
                'risk_trend': 'Increasing' if next_year_high_risk > high_audit_risk else 'Stable'
            }
        
        # Industry risk analysis
        industry_risk = assessments_df.groupby('Industry').agg({
            'current_audit_risk_probability': 'mean',
            'Current_Risk_Flags': 'mean',
            'Turnover': 'sum',
            'ClientID': 'count'
        }).round(3)
        
        industry_risk.columns = ['Avg_Audit_Risk', 'Avg_Risk_Flags', 'Industry_Revenue', 'Client_Count']
        industry_risk = industry_risk.sort_values('Avg_Audit_Risk', ascending=False)
        
        # Risk concentration analysis
        risk_concentration = {
            'top_10_percent_risk_contribution': self._calculate_risk_concentration(assessments_df),
            'industry_concentration': self._analyze_industry_concentration(assessments_df),
            'size_based_risk_analysis': self._analyze_size_based_risk(assessments_df)
        }
        
        self.risk_analytics = {
            'portfolio_overview': {
                'total_clients': total_clients,
                'total_portfolio_value': total_portfolio_value,
                'average_client_size': total_portfolio_value / total_clients
            },
            'risk_distribution': risk_distribution,
            'industry_analysis': industry_risk.to_dict('index'),
            'risk_concentration': risk_concentration
        }
        
        print(f"   Portfolio Analysis Complete:")
        print(f"   - Total Clients: {total_clients:,}")
        print(f"   - Portfolio Value: ₹{total_portfolio_value/10**7:.1f} Cr")
        if 'audit_risk' in risk_distribution:
            print(f"   - High Risk Clients: {risk_distribution['audit_risk']['high_risk_count']}")
            print(f"   - Critical Risk Clients: {risk_distribution['audit_risk']['critical_risk_count']}")
        
        return True
    
    def _calculate_risk_concentration(self, assessments_df):
        """Calculate risk concentration in portfolio"""
        # Sort by risk probability
        if 'current_audit_risk_probability' in assessments_df.columns:
            sorted_by_risk = assessments_df.sort_values('current_audit_risk_probability', ascending=False)
            top_10_percent = int(len(sorted_by_risk) * 0.1)
            
            top_risk_clients = sorted_by_risk.head(top_10_percent)
            risk_concentration = {
                'percentage_of_portfolio_value': float(top_risk_clients['Turnover'].sum() / assessments_df['Turnover'].sum() * 100),
                'average_risk_score': float(top_risk_clients['current_audit_risk_probability'].mean()),
                'requires_immediate_attention': int((top_risk_clients['current_audit_risk_probability'] > 0.8).sum())
            }
        else:
            risk_concentration = {'data_not_available': True}
        
        return risk_concentration
    
    def _analyze_industry_concentration(self, assessments_df):
        """Analyze risk concentration by industry"""
        industry_stats = assessments_df.groupby('Industry').agg({
            'current_audit_risk_probability': 'mean',
            'Turnover': 'sum',
            'ClientID': 'count'
        })
        
        # Find highest risk industry
        highest_risk_industry = industry_stats['current_audit_risk_probability'].idxmax()
        
        return {
            'highest_risk_industry': highest_risk_industry,
            'highest_risk_score': float(industry_stats.loc[highest_risk_industry, 'current_audit_risk_probability']),
            'industry_diversification_score': float(1 / industry_stats['ClientID'].std()) if industry_stats['ClientID'].std() > 0 else 1.0
        }
    
    def _analyze_size_based_risk(self, assessments_df):
        """Analyze risk patterns by client size"""
        # Categorize by turnover
        assessments_df['Size_Category'] = pd.cut(assessments_df['Turnover'], 
                                                bins=[0, 2e7, 1e8, 5e8, float('inf')],
                                                labels=['Small', 'Medium', 'Large', 'Enterprise'])
        
        size_risk = assessments_df.groupby('Size_Category').agg({
            'current_audit_risk_probability': 'mean',
            'Current_Risk_Flags': 'mean',
            'ClientID': 'count'
        })
        
        return size_risk.to_dict('index')
    
    def generate_intelligent_recommendations(self, assessments_df):
        """Generate AI-powered recommendations based on portfolio analysis"""
        print("💡 Generating intelligent recommendations...")
        
        recommendations = {
            'immediate_actions': [],
            'medium_term_strategies': [],
            'long_term_initiatives': [],
            'client_specific_actions': {}
        }
        
        # Immediate actions based on critical risks
        if 'audit_risk' in self.risk_analytics.get('risk_distribution', {}):
            critical_count = self.risk_analytics['risk_distribution']['audit_risk']['critical_risk_count']
            high_risk_count = self.risk_analytics['risk_distribution']['audit_risk']['high_risk_count']
            
            if critical_count > 0:
                recommendations['immediate_actions'].extend([
                    f"🚨 URGENT: {critical_count} clients require immediate audit preparation",
                    "📞 Schedule emergency compliance reviews within 48 hours",
                    "📋 Initiate comprehensive documentation audit for critical risk clients",
                    "🤝 Consider engaging specialized tax consultants for high-risk cases"
                ])
            
            if high_risk_count > 5:
                recommendations['immediate_actions'].append(
                    f"⚠️ Enhanced monitoring required for {high_risk_count} high-risk clients"
                )
        
        # Medium-term strategies
        portfolio_value = self.risk_analytics['portfolio_overview']['total_portfolio_value']
        
        recommendations['medium_term_strategies'].extend([
            "📊 Implement automated risk monitoring dashboard",
            "🔍 Establish quarterly compliance health checks",
            "📚 Develop client-specific tax optimization strategies",
            "🏭 Create industry-specific compliance protocols"
        ])
        
        # Risk-based pricing recommendations
        if portfolio_value > 1e9:  # > 100 Cr portfolio
            recommendations['medium_term_strategies'].append(
                "💰 Consider implementing risk-based fee structures"
            )
        
        # Long-term initiatives
        recommendations['long_term_initiatives'].extend([
            "🤖 Invest in AI-powered compliance monitoring systems",
            "📖 Develop comprehensive tax risk management training program",
            "🔗 Establish partnerships with regulatory compliance experts",
            "📈 Create predictive analytics for regulatory change impact"
        ])
        
        # Client-specific recommendations
        if assessments_df is not None and len(assessments_df) > 0:
            # Focus on top 10 highest risk clients
            high_risk_clients = assessments_df.nlargest(10, 'current_audit_risk_probability')
            
            for _, client in high_risk_clients.iterrows():
                client_name = client['ClientName']
                risk_prob = client.get('current_audit_risk_probability', 0)
                
                client_recommendations = []
                
                if risk_prob > 0.8:
                    client_recommendations.extend([
                        "🚨 Critical priority - immediate intervention required",
                        "📞 Schedule meeting within 24 hours",
                        "📋 Comprehensive compliance audit needed",
                        "⚖️ Legal review recommended"
                    ])
                elif risk_prob > 0.6:
                    client_recommendations.extend([
                        "⚠️ High priority - review within one week",
                        "📊 Enhanced documentation review",
                        "🎯 Targeted risk mitigation strategies",
                        "📅 Monthly monitoring recommended"
                    ])
                else:
                    client_recommendations.extend([
                        "📋 Standard compliance review",
                        "📈 Quarterly risk assessment",
                        "💼 Proactive tax planning session"
                    ])
                
                recommendations['client_specific_actions'][client_name] = client_recommendations
        
        self.recommendations = recommendations
        print(f"✅ Generated {len(recommendations['immediate_actions'])} immediate actions")
        print(f"   and {len(recommendations['client_specific_actions'])} client-specific recommendations")
        
        return recommendations
    
    def create_executive_report(self, output_filename="executive_tax_risk_report.txt"):
        """Generate comprehensive executive report"""
        if not self.risk_analytics or not self.recommendations:
            print("❌ Missing analytics or recommendations for report generation")
            return False
        
        print("📄 Generating executive report...")
        
        report_sections = []
        
        # Header
        report_sections.extend([
            "=" * 80,
            "EXECUTIVE TAX RISK MANAGEMENT REPORT",
            "=" * 80,
            f"Generated: {pd.Timestamp.now().strftime('%B %d, %Y at %I:%M %p')}",
            f"Report Period: Financial Year 2023-24",
            ""
        ])
        
        # Executive Summary
        portfolio_stats = self.risk_analytics['portfolio_overview']
        risk_dist = self.risk_analytics.get('risk_distribution', {})
        
        report_sections.extend([
            "📋 EXECUTIVE SUMMARY",
            "-" * 40,
            f"Portfolio Overview:",
            f"  • Total Clients Under Management: {portfolio_stats['total_clients']:,}",
            f"  • Combined Portfolio Value: ₹{portfolio_stats['total_portfolio_value']/10**7:.1f} Crores",
            f"  • Average Client Size: ₹{portfolio_stats['average_client_size']/10**5:.1f} Lakhs",
            ""
        ])
        
        if 'audit_risk' in risk_dist:
            audit_risk = risk_dist['audit_risk']
            report_sections.extend([
                f"Risk Assessment:",
                f"  • High Risk Clients: {audit_risk['high_risk_count']} ({audit_risk['high_risk_percentage']:.1f}%)",
                f"  • Critical Risk Clients: {audit_risk['critical_risk_count']}",
                f"  • Portfolio Value at Risk: ₹{audit_risk['portfolio_value_at_risk']/10**7:.1f} Crores",
                ""
            ])
        
        # Immediate Actions Required
        report_sections.extend([
            "🚨 IMMEDIATE ACTIONS REQUIRED",
            "-" * 40
        ])
        
        for i, action in enumerate(self.recommendations['immediate_actions'], 1):
            report_sections.append(f"{i}. {action}")
        
        report_sections.append("")
        
        # Industry Analysis
        if 'industry_analysis' in self.risk_analytics:
            report_sections.extend([
                "🏭 INDUSTRY RISK ANALYSIS",
                "-" * 40
            ])
            
            industry_data = self.risk_analytics['industry_analysis']
            sorted_industries = sorted(industry_data.items(), 
                                     key=lambda x: x[1].get('Avg_Audit_Risk', 0), 
                                     reverse=True)
            
            for industry, stats in sorted_industries[:5]:
                report_sections.append(
                    f"{industry}: Risk Score {stats.get('Avg_Audit_Risk', 0):.3f}, "
                    f"Clients: {stats.get('Client_Count', 0)}, "
                    f"Revenue: ₹{stats.get('Industry_Revenue', 0)/10**7:.1f}Cr"
                )
            
            report_sections.append("")
        
        # Strategic Recommendations
        report_sections.extend([
            "📈 STRATEGIC RECOMMENDATIONS",
            "-" * 40,
            "",
            "Medium-term Strategies:"
        ])
        
        for strategy in self.recommendations['medium_term_strategies']:
            report_sections.append(f"  • {strategy}")
        
        report_sections.extend([
            "",
            "Long-term Initiatives:"
        ])
        
        for initiative in self.recommendations['long_term_initiatives']:
            report_sections.append(f"  • {initiative}")
        
        # High-Priority Client Actions
        report_sections.extend([
            "",
            "🎯 HIGH-PRIORITY CLIENT ACTIONS",
            "-" * 40
        ])
        
        priority_clients = list(self.recommendations['client_specific_actions'].items())[:5]
        for client_name, actions in priority_clients:
            report_sections.append(f"\n{client_name}:")
            for action in actions:
                report_sections.append(f"  {action}")
        
        # Footer
        report_sections.extend([
            "",
            "=" * 80,
            "This report was generated by the Enhanced Tax Risk Management System",
            f"Next review recommended: {pd.Timestamp.now() + pd.Timedelta(days=30):%B %d, %Y}",
            "=" * 80
        ])
        
        # Write to file
        try:
            with open(output_filename, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_sections))
            print(f"📄 Executive report saved: {output_filename}")
            return True
        except Exception as e:
            print(f"❌ Error saving report: {e}")
            return False


class EnhancedTaxRiskSystem:
    """
    Main orchestrator for the enhanced tax risk management system
    """
    
    def __init__(self):
        self.data_agent = EnhancedDataCollectionAgent()
        self.forecasting_agent = EnhancedRiskForecastingAgent()
        self.advisory_agent = EnhancedAdvisoryAgent()
        
    def execute_comprehensive_analysis(self, data_file_path):
        """Execute complete enhanced tax risk analysis pipeline"""
        print("🚀 ENHANCED TAX RISK MANAGEMENT SYSTEM")
        print("=" * 80)
        
        # Phase 1: Enhanced Data Processing
        print("\n🔍 PHASE 1: ENHANCED DATA COLLECTION & VALIDATION")
        print("-" * 60)
        
        if not self.data_agent.load_data(data_file_path):
            return False
        
        if not self.data_agent.comprehensive_data_validation():
            print("⚠️ Data quality issues detected. Proceeding with enhanced cleaning...")
        
        clean_data = self.data_agent.intelligent_data_cleaning()
        if clean_data is None:
            return False
        
        model_features = self.data_agent.get_model_features()
        print(f"   Model features identified: {len(model_features)}")
        
        # Phase 2: Advanced Risk Modeling
        print("\n🤖 PHASE 2: ADVANCED RISK MODELING & PREDICTION")
        print("-" * 60)
        
        if not self.forecasting_agent.train_advanced_models(clean_data, model_features):
            return False
        
        risk_assessments = self.forecasting_agent.batch_risk_assessment(clean_data, model_features)
        if risk_assessments is None:
            return False
        
        # Phase 3: Strategic Advisory Analysis
        print("\n💡 PHASE 3: STRATEGIC ADVISORY & RECOMMENDATIONS")
        print("-" * 60)
        
        if not self.advisory_agent.analyze_portfolio_risk(risk_assessments, clean_data):
            return False
        
        recommendations = self.advisory_agent.generate_intelligent_recommendations(risk_assessments)
        
        # Generate executive report
        if self.advisory_agent.create_executive_report():
            print("\n🎉 ANALYSIS COMPLETED SUCCESSFULLY!")
            print("=" * 80)
            
            # Summary statistics
            total_clients = len(risk_assessments)
            high_risk_clients = 0
            
            if 'current_audit_risk_probability' in risk_assessments.columns:
                high_risk_clients = (risk_assessments['current_audit_risk_probability'] > 0.5).sum()
            
            print(f"\n📊 FINAL SUMMARY:")
            print(f"   Data Quality Score: {self.data_agent.data_quality_score:.1f}%")
            print(f"   Total Clients Analyzed: {total_clients:,}")
            print(f"   High Risk Clients Identified: {high_risk_clients}")
            print(f"   Models Trained: {len(self.forecasting_agent.models)}")
            print(f"   Recommendations Generated: {len(recommendations['immediate_actions'])}")
            print(f"   Executive Report: executive_tax_risk_report.txt")
            
            # Save detailed results
            risk_assessments.to_csv("detailed_client_risk_assessments.csv", index=False)
            clean_data.to_csv("processed_tax_data_enhanced.csv", index=False)
            
            print(f"\n📁 Additional Files Generated:")
            print(f"   • detailed_client_risk_assessments.csv")
            print(f"   • processed_tax_data_enhanced.csv")
            
            return {
                'clean_data': clean_data,
                'risk_assessments': risk_assessments,
                'recommendations': recommendations,
                'system_performance': {
                    'data_quality': self.data_agent.data_quality_score,
                    'models_trained': len(self.forecasting_agent.models),
                    'clients_assessed': total_clients
                }
            }
        
        return False


def main():
    """Main execution function"""
    
    print("Enhanced Tax Risk Management System")
    print("Initializing system...")
    
    # Initialize system
    system = EnhancedTaxRiskSystem()
    
    # Data file path - update this to your file location
    data_file_path = "enhanced_synthetic_tax_data.csv"
    
    # Execute comprehensive analysis
    results = system.execute_comprehensive_analysis(data_file_path)
    
    if results:
        print("\n🎯 NEXT STEPS:")
        print("1. Review the executive report for key insights")
        print("2. Prioritize immediate actions for critical risk clients")
        print("3. Implement recommended monitoring procedures")
        print("4. Schedule follow-up assessments based on risk levels")
        print("5. Consider system recommendations for long-term improvements")
    else:
        print("\n❌ Analysis failed. Please check:")
        print("1. Data file exists and is accessible")
        print("2. Data contains required columns")
        print("3. Sufficient data quality for modeling")

if __name__ == "__main__":
    main()