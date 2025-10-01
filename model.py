import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class FuzzyLogicCompliance:
    """
    Advanced Fuzzy Logic System for Tax Compliance Assessment
    Implements triangular and trapezoidal membership functions
    """
    
    def __init__(self):
        self.membership_functions = self._initialize_membership_functions()
        self.fuzzy_rules = self._initialize_fuzzy_rules()
    
    def _initialize_membership_functions(self):
        """Define membership functions for all input parameters"""
        return {
            'deduction_ratio': {
                'low': lambda x: max(0, min(1, (0.2 - x) / 0.15)) if x <= 0.2 else 0,
                'medium': lambda x: max(0, min((x - 0.05) / 0.15, (0.35 - x) / 0.15)) if 0.05 <= x <= 0.35 else 0,
                'high': lambda x: max(0, min((x - 0.2) / 0.15, 1)) if x >= 0.2 else 0,
                'very_high': lambda x: max(0, (x - 0.35) / 0.15) if x >= 0.35 else 0
            },
            'cash_ratio': {
                'low': lambda x: max(0, (0.1 - x) / 0.08) if x <= 0.1 else 0,
                'medium': lambda x: max(0, min((x - 0.02) / 0.08, (0.25 - x) / 0.15)) if 0.02 <= x <= 0.25 else 0,
                'high': lambda x: max(0, (x - 0.1) / 0.15) if x >= 0.1 else 0
            },
            'risk_flags': {
                'low': lambda x: max(0, (2 - x) / 2) if x <= 2 else 0,
                'medium': lambda x: max(0, min((x - 0) / 2, (4 - x) / 2)) if 0 <= x <= 4 else 0,
                'high': lambda x: max(0, min((x - 2) / 2, 1)) if x >= 2 else 0,
                'very_high': lambda x: max(0, (x - 4) / 2) if x >= 4 else 0
            },
            'filing_delay': {
                'low': lambda x: max(0, (15 - x) / 15) if x <= 15 else 0,
                'medium': lambda x: max(0, min((x - 0) / 15, (45 - x) / 30)) if 0 <= x <= 45 else 0,
                'high': lambda x: max(0, (x - 15) / 30) if x >= 15 else 0
            },
            'penalty_ratio': {
                'low': lambda x: max(0, (0.01 - x) / 0.01) if x <= 0.01 else 0,
                'medium': lambda x: max(0, min((x - 0) / 0.01, (0.05 - x) / 0.04)) if 0 <= x <= 0.05 else 0,
                'high': lambda x: max(0, (x - 0.01) / 0.04) if x >= 0.01 else 0
            },
            'management_quality': {
                'poor': lambda x: max(0, (0.4 - x) / 0.4) if x <= 0.4 else 0,
                'average': lambda x: max(0, min((x - 0.2) / 0.2, (0.8 - x) / 0.2)) if 0.2 <= x <= 0.8 else 0,
                'good': lambda x: max(0, (x - 0.6) / 0.4) if x >= 0.6 else 0
            }
        }
    
    def _initialize_fuzzy_rules(self):
        """Define comprehensive fuzzy rules for compliance scoring"""
        return [
            # Format: (conditions, output_score, confidence_weight)
            ({'deduction_ratio': 'low', 'cash_ratio': 'low', 'risk_flags': 'low', 'management_quality': 'good'}, 95, 1.0),
            ({'deduction_ratio': 'low', 'cash_ratio': 'low', 'risk_flags': 'medium', 'management_quality': 'good'}, 85, 0.9),
            ({'deduction_ratio': 'low', 'cash_ratio': 'medium', 'risk_flags': 'low', 'management_quality': 'average'}, 80, 0.8),
            ({'deduction_ratio': 'medium', 'cash_ratio': 'low', 'risk_flags': 'low', 'management_quality': 'good'}, 75, 0.8),
            ({'deduction_ratio': 'medium', 'cash_ratio': 'medium', 'risk_flags': 'medium', 'management_quality': 'average'}, 60, 0.7),
            ({'deduction_ratio': 'high', 'cash_ratio': 'low', 'risk_flags': 'medium', 'management_quality': 'average'}, 55, 0.6),
            ({'deduction_ratio': 'high', 'cash_ratio': 'medium', 'risk_flags': 'high', 'management_quality': 'poor'}, 35, 0.8),
            ({'deduction_ratio': 'very_high', 'cash_ratio': 'high', 'risk_flags': 'very_high', 'management_quality': 'poor'}, 20, 1.0),
            
            # Additional specific scenarios
            ({'risk_flags': 'very_high', 'penalty_ratio': 'high'}, 25, 0.9),
            ({'filing_delay': 'high', 'management_quality': 'poor'}, 40, 0.7),
            ({'deduction_ratio': 'very_high', 'cash_ratio': 'high'}, 30, 0.8),
        ]
    
    def calculate_membership_degrees(self, inputs):
        """Calculate membership degrees for all input variables"""
        memberships = {}
        
        for variable, value in inputs.items():
            if variable in self.membership_functions:
                memberships[variable] = {}
                for fuzzy_set, func in self.membership_functions[variable].items():
                    memberships[variable][fuzzy_set] = func(value)
        
        return memberships
    
    def evaluate_fuzzy_rules(self, memberships):
        """Apply fuzzy rules using Mamdani inference method"""
        rule_outputs = []
        
        for rule_conditions, output_score, confidence_weight in self.fuzzy_rules:
            # Calculate rule activation strength using minimum t-norm
            activation_strength = 1.0
            
            for variable, fuzzy_set in rule_conditions.items():
                if variable in memberships and fuzzy_set in memberships[variable]:
                    activation_strength = min(activation_strength, memberships[variable][fuzzy_set])
                else:
                    activation_strength = 0  # Rule doesn't apply
                    break
            
            if activation_strength > 0:
                weighted_activation = activation_strength * confidence_weight
                rule_outputs.append((weighted_activation, output_score))
        
        return rule_outputs
    
    def defuzzify_output(self, rule_outputs):
        """Defuzzify using weighted average method"""
        if not rule_outputs:
            return 50  # Default neutral score
        
        total_weight = sum(weight for weight, _ in rule_outputs)
        if total_weight == 0:
            return 50
        
        weighted_sum = sum(weight * score for weight, score in rule_outputs)
        return weighted_sum / total_weight
    
    def calculate_compliance_score(self, deduction_ratio, cash_ratio, risk_flags, 
                                 filing_delay, penalty_ratio, management_quality):
        """Main method to calculate fuzzy compliance score"""
        
        inputs = {
            'deduction_ratio': deduction_ratio,
            'cash_ratio': cash_ratio,
            'risk_flags': risk_flags,
            'filing_delay': filing_delay / 30,  # Normalize to 0-3 scale
            'penalty_ratio': penalty_ratio,
            'management_quality': management_quality
        }
        
        # Calculate membership degrees
        memberships = self.calculate_membership_degrees(inputs)
        
        # Apply fuzzy rules
        rule_outputs = self.evaluate_fuzzy_rules(memberships)
        
        # Defuzzify to get final score
        compliance_score = self.defuzzify_output(rule_outputs)
        
        # Ensure score is within valid range
        return max(20, min(100, compliance_score))


class EnhancedTaxRiskModels:
    """
    Enhanced Tax Risk Assessment Models with Fuzzy Logic Integration
    """
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_importance = {}
        self.model_performance = {}
        self.fuzzy_compliance = FuzzyLogicCompliance()
        
    def load_and_prepare_data(self, dataset_path):
        """Load and prepare enhanced dataset with proper feature engineering"""
        print("Loading enhanced tax dataset...")
        
        try:
            df = pd.read_csv(dataset_path)
            print(f"Dataset loaded: {df.shape}")
            print(f"Clients: {df['ClientID'].nunique()}, Years: {sorted(df['Year'].unique())}")
            
            # Validate required columns
            required_cols = ['ClientID', 'Year', 'Turnover', 'DeductionRatio', 'TotalRiskFlags', 
                           'Compliance_Score', 'CashTransactionRatio', 'Filing_Delay_Days']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Enhanced feature engineering
            df = self._advanced_feature_engineering(df)
            
            return df
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            raise
    
    def _advanced_feature_engineering(self, df):
        """Advanced feature engineering with domain knowledge"""
        print("Performing advanced feature engineering...")
        
        # Ensure numeric types
        numeric_cols = ['Turnover', 'DeductionsClaimed', 'SalaryExpense', 'Depreciation', 
                       'OtherExpenses', 'TDS_Deducted', 'GST_ITC_Claimed', 'Penalty_Amount',
                       'Filing_Delay_Days', 'Documentation_Score', 'Compliance_Score',
                       'CashTransactionRatio', 'Management_Quality']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # Advanced financial ratios
        df['Expense_Efficiency_Ratio'] = np.where(df['Turnover'] > 0,
            (df['SalaryExpense'] + df['OtherExpenses'] + df['Depreciation']) / df['Turnover'], 0)
        
        df['Tax_Optimization_Aggressiveness'] = np.where(df['Turnover'] > 0,
            df['DeductionsClaimed'] / (df['Turnover'] * 0.30), 1)  # Against 30% tax rate
        
        df['Cash_Risk_Score'] = df['CashTransactionRatio'] * 100  # Convert to 0-100 scale
        
        df['Penalty_Impact_Ratio'] = np.where(df['Turnover'] > 0,
            df['Penalty_Amount'] / df['Turnover'], 0)
        
        # Compliance trend indicators (year-over-year)
        df = df.sort_values(['ClientID', 'Year'])
        df['Compliance_Trend'] = df.groupby('ClientID')['Compliance_Score'].pct_change().fillna(0)
        df['Risk_Trend'] = df.groupby('ClientID')['TotalRiskFlags'].diff().fillna(0)
        
        # Industry risk benchmarking
        industry_benchmarks = df.groupby('Industry').agg({
            'DeductionRatio': 'median',
            'TotalRiskFlags': 'median',
            'Compliance_Score': 'median'
        })
        
        # Create relative risk indicators
        df = df.merge(industry_benchmarks, left_on='Industry', right_index=True, 
                     suffixes=('', '_Industry_Median'))
        
        df['Deduction_Deviation_Score'] = (df['DeductionRatio'] - df['DeductionRatio_Industry_Median']) / df['DeductionRatio_Industry_Median']
        df['Risk_Deviation_Score'] = df['TotalRiskFlags'] - df['TotalRiskFlags_Industry_Median']
        
        # Business maturity indicators
        df['Business_Age'] = df['Year'] - df.groupby('ClientID')['Year'].transform('min')
        df['Business_Stability'] = df.groupby('ClientID')['Turnover'].transform('std') / df.groupby('ClientID')['Turnover'].transform('mean')
        df['Business_Stability'] = df['Business_Stability'].fillna(0)
        
        # Encode categorical variables
        categorical_cols = ['Industry', 'EntityType', 'GrowthPattern', 'BaseSize']
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Create composite risk scores using fuzzy logic
        df['Fuzzy_Compliance_Score'] = df.apply(self._calculate_fuzzy_score, axis=1)
        
        # Handle missing values
        numeric_feature_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_feature_cols] = df[numeric_feature_cols].replace([np.inf, -np.inf], np.nan)
        
        imputer = SimpleImputer(strategy='median')
        df[numeric_feature_cols] = imputer.fit_transform(df[numeric_feature_cols])
        
        print(f"Feature engineering complete. Dataset shape: {df.shape}")
        return df
    
    def _calculate_fuzzy_score(self, row):
        """Calculate fuzzy compliance score for each row"""
        try:
            return self.fuzzy_compliance.calculate_compliance_score(
                deduction_ratio=row.get('DeductionRatio', 0),
                cash_ratio=row.get('CashTransactionRatio', 0),
                risk_flags=row.get('TotalRiskFlags', 0),
                filing_delay=row.get('Filing_Delay_Days', 0),
                penalty_ratio=row.get('Penalty_Impact_Ratio', 0),
                management_quality=row.get('Management_Quality', 0.5)
            )
        except:
            return row.get('Compliance_Score', 50)  # Fallback to original score
    
    def prepare_target_variables(self, df):
        """Create realistic target variables for prediction"""
        
        # Audit Risk Target (based on multiple factors)
        audit_conditions = [
            df['TotalRiskFlags'] >= 3,
            df['DeductionRatio'] > 0.30,
            df['Penalty_Amount'] > 25000,
            df['Filing_Delay_Days'] > 30,
            df['Compliance_Score'] < 60,
            df['CashTransactionRatio'] > 0.20,
            df['Audit_History'] == 1
        ]
        
        audit_risk_score = sum(audit_conditions)
        df['High_Audit_Risk'] = (audit_risk_score >= 2).astype(int)
        
        # Next Year Risk Prediction Target
        df = df.sort_values(['ClientID', 'Year'])
        df['Next_Year_Risk_Flags'] = df.groupby('ClientID')['TotalRiskFlags'].shift(-1)
        df['Next_Year_High_Risk'] = (df['Next_Year_Risk_Flags'] > 2).astype(int)
        
        # Penalty Risk Score (continuous target)
        df['Log_Penalty_Risk'] = np.log1p(df['Penalty_Amount'])
        
        print(f"Target variable distributions:")
        print(f"Current Audit Risk: {df['High_Audit_Risk'].value_counts()}")
        print(f"Next Year High Risk: {df['Next_Year_High_Risk'].value_counts()}")
        
        return df
    
    def build_audit_risk_classifier(self, df):
        """Build advanced audit risk classification model"""
        print("\n" + "="*60)
        print("BUILDING ENHANCED AUDIT RISK CLASSIFIER")
        print("="*60)
        
        # Feature selection
        feature_cols = [
            'DeductionRatio', 'Tax_Optimization_Aggressiveness', 'Cash_Risk_Score',
            'TotalRiskFlags', 'Expense_Efficiency_Ratio', 'Penalty_Impact_Ratio',
            'Filing_Delay_Days', 'Documentation_Score', 'Fuzzy_Compliance_Score',
            'Compliance_Trend', 'Risk_Trend', 'Deduction_Deviation_Score',
            'Risk_Deviation_Score', 'Business_Age', 'Business_Stability',
            'Management_Quality', 'Tax_Planning_Sophistication'
        ]
        
        # Add encoded categorical features
        encoded_cols = [col for col in df.columns if col.endswith('_encoded')]
        feature_cols.extend(encoded_cols)
        
        # Prepare data
        available_features = [col for col in feature_cols if col in df.columns]
        X = df[available_features].fillna(0)
        y = df['High_Audit_Risk']
        
        print(f"Using {len(available_features)} features for {len(X)} samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        # Scale features
        self.scalers['audit'] = StandardScaler()
        X_train_scaled = self.scalers['audit'].fit_transform(X_train)
        X_test_scaled = self.scalers['audit'].transform(X_test)
        
        # Train multiple models
        models_to_try = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, 
                                                   max_depth=12, class_weight='balanced'),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=6)
        }
        
        best_model = None
        best_score = 0
        best_name = ""
        
        for name, model in models_to_try.items():
            print(f"\nTraining {name}...")
            
            if name == 'Logistic Regression':
                model.fit(X_train_scaled, y_train)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                model.fit(X_train, y_train)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Evaluate using ROC-AUC
            auc_score = roc_auc_score(y_test, y_pred_proba)
            print(f"{name} ROC-AUC: {auc_score:.4f}")
            
            if auc_score > best_score:
                best_score = auc_score
                best_model = model
                best_name = name
        
        self.models['audit_classifier'] = best_model
        self.model_performance['audit_classifier'] = {'auc': best_score, 'model_type': best_name}
        
        # Feature importance
        if hasattr(best_model, 'feature_importances_'):
            self.feature_importance['audit_classifier'] = pd.DataFrame({
                'feature': available_features,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
        elif hasattr(best_model, 'coef_'):
            self.feature_importance['audit_classifier'] = pd.DataFrame({
                'feature': available_features,
                'importance': np.abs(best_model.coef_[0])
            }).sort_values('importance', ascending=False)
        
        print(f"\nBest Model: {best_name} (AUC: {best_score:.4f})")
        print("\nTop 10 Most Important Features:")
        print(self.feature_importance['audit_classifier'].head(10))
        
        return available_features
    
    def build_next_year_risk_predictor(self, df, feature_cols):
        """Build next year risk prediction model"""
        print("\n" + "="*60)
        print("BUILDING NEXT YEAR RISK PREDICTOR")
        print("="*60)
        
        # Filter out rows without next year data
        prediction_data = df.dropna(subset=['Next_Year_High_Risk'])
        
        if len(prediction_data) == 0:
            print("No data available for next year prediction")
            return
        
        X = prediction_data[feature_cols].fillna(0)
        y = prediction_data['Next_Year_High_Risk']
        
        print(f"Prediction dataset: {len(X)} samples")
        print(f"Next year risk distribution: {y.value_counts().to_dict()}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        # Train Random Forest for interpretability
        rf_model = RandomForestClassifier(
            n_estimators=150, 
            max_depth=15, 
            random_state=42,
            class_weight='balanced'
        )
        
        rf_model.fit(X_train, y_train)
        
        # Evaluate
        y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        self.models['next_year_predictor'] = rf_model
        self.model_performance['next_year_predictor'] = {'auc': auc_score}
        
        # Feature importance
        self.feature_importance['next_year_predictor'] = pd.DataFrame({
            'feature': feature_cols,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"Next Year Risk Predictor AUC: {auc_score:.4f}")
        print("\nTop Predictive Features:")
        print(self.feature_importance['next_year_predictor'].head(10))
    
    def build_penalty_amount_predictor(self, df, feature_cols):
        """Build penalty amount prediction model"""
        print("\n" + "="*60)
        print("BUILDING PENALTY AMOUNT PREDICTOR")
        print("="*60)
        
        # Filter to cases with penalties for better model training
        penalty_data = df[df['Penalty_Amount'] > 0]
        
        if len(penalty_data) < 50:
            print("Insufficient penalty data for training robust model")
            return
        
        X = penalty_data[feature_cols].fillna(0)
        y = penalty_data['Log_Penalty_Risk']
        
        print(f"Penalty prediction dataset: {len(X)} samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        
        # Train Random Forest Regressor
        rf_regressor = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=42
        )
        
        rf_regressor.fit(X_train, y_train)
        
        # Evaluate
        y_pred = rf_regressor.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        self.models['penalty_predictor'] = rf_regressor
        self.model_performance['penalty_predictor'] = {'r2': r2, 'rmse': rmse}
        
        print(f"Penalty Predictor R²: {r2:.4f}, RMSE: {rmse:.4f}")
    
    def generate_client_risk_assessment(self, client_data, feature_cols):
        """Generate comprehensive risk assessment for a client"""
        
        if not self.models:
            raise ValueError("Models not trained. Run build_models() first.")
        
        # Prepare client features
        if isinstance(client_data, pd.Series):
            X = client_data[feature_cols].fillna(0).values.reshape(1, -1)
        else:
            X = client_data[feature_cols].fillna(0).values
        
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        assessment = {}
        
        # Current audit risk assessment
        if 'audit_classifier' in self.models:
            model = self.models['audit_classifier']
            if 'Logistic Regression' in str(type(model)):
                X_scaled = self.scalers['audit'].transform(X)
                audit_prob = model.predict_proba(X_scaled)[0][1]
            else:
                audit_prob = model.predict_proba(X)[0][1]
            
            assessment['current_audit_risk_probability'] = float(audit_prob)
            assessment['current_audit_risk_level'] = 'High' if audit_prob > 0.5 else 'Low'
        
        # Next year risk prediction
        if 'next_year_predictor' in self.models:
            next_year_prob = self.models['next_year_predictor'].predict_proba(X)[0][1]
            assessment['next_year_risk_probability'] = float(next_year_prob)
            assessment['next_year_risk_level'] = 'High' if next_year_prob > 0.5 else 'Low'
        
        # Penalty risk assessment
        if 'penalty_predictor' in self.models:
            log_penalty_pred = self.models['penalty_predictor'].predict(X)[0]
            estimated_penalty = max(0, np.expm1(log_penalty_pred))
            assessment['estimated_penalty_amount'] = float(estimated_penalty)
        
        # Fuzzy compliance assessment
        if isinstance(client_data, pd.Series):
            fuzzy_score = self._calculate_fuzzy_score(client_data)
            assessment['fuzzy_compliance_score'] = float(fuzzy_score)
        
        return assessment
    
    def generate_comprehensive_report(self, df):
        """Generate comprehensive model performance and insights report"""
        print("\n" + "="*80)
        print("COMPREHENSIVE TAX RISK MODEL ANALYSIS")
        print("="*80)
        
        print(f"\nDataset Overview:")
        print(f"Total Records: {len(df):,}")
        print(f"Unique Clients: {df['ClientID'].nunique():,}")
        print(f"Years: {sorted(df['Year'].unique())}")
        
        print(f"\nModel Performance Summary:")
        for model_name, performance in self.model_performance.items():
            print(f"\n{model_name}:")
            for metric, value in performance.items():
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")
        
        print(f"\nRisk Distribution Analysis:")
        if 'High_Audit_Risk' in df.columns:
            audit_risk_dist = df['High_Audit_Risk'].value_counts()
            print(f"Current Audit Risk: High: {audit_risk_dist.get(1, 0)}, Low: {audit_risk_dist.get(0, 0)}")
        
        if 'Next_Year_High_Risk' in df.columns:
            next_year_dist = df['Next_Year_High_Risk'].value_counts()
            print(f"Next Year Risk: High: {next_year_dist.get(1, 0)}, Low: {next_year_dist.get(0, 0)}")
        
        # Compliance score analysis
        print(f"\nCompliance Score Analysis:")
        print(f"Original Compliance Score - Mean: {df['Compliance_Score'].mean():.1f}, Std: {df['Compliance_Score'].std():.1f}")
        if 'Fuzzy_Compliance_Score' in df.columns:
            print(f"Fuzzy Compliance Score - Mean: {df['Fuzzy_Compliance_Score'].mean():.1f}, Std: {df['Fuzzy_Compliance_Score'].std():.1f}")
        
        # Industry risk analysis
        print(f"\nIndustry Risk Profile:")
        industry_analysis = df.groupby('Industry').agg({
            'High_Audit_Risk': 'mean',
            'TotalRiskFlags': 'mean',
            'Compliance_Score': 'mean',
            'Fuzzy_Compliance_Score': 'mean' if 'Fuzzy_Compliance_Score' in df.columns else 'count'
        }).round(3)
        print(industry_analysis.sort_values('High_Audit_Risk', ascending=False))
        
        return True


def main():
    """Main execution function with comprehensive model building"""
    print("ENHANCED TAX RISK MODELING SYSTEM")
    print("="*60)
    print("Features:")
    print("- Advanced Fuzzy Logic Compliance Scoring")
    print("- Multi-model Risk Assessment")
    print("- Industry Benchmarking")
    print("- Next Year Risk Prediction")
    print("="*60)
    
    # Initialize enhanced model system
    models = EnhancedTaxRiskModels()
    
    # Dataset path - update this to your file location
    dataset_path = "enhanced_synthetic_tax_data.csv"
    
    try:
        # Load and prepare data
        print("\n1. Loading and preparing data...")
        df = models.load_and_prepare_data(dataset_path)
        
        # Prepare target variables
        print("\n2. Preparing target variables...")
        df = models.prepare_target_variables(df)
        
        # Build audit risk classifier
        print("\n3. Building audit risk classifier...")
        feature_cols = models.build_audit_risk_classifier(df)
        
        # Build next year risk predictor
        print("\n4. Building next year risk predictor...")
        models.build_next_year_risk_predictor(df, feature_cols)
        
        # Build penalty amount predictor
        print("\n5. Building penalty amount predictor...")
        models.build_penalty_amount_predictor(df, feature_cols)
        
        # Generate comprehensive report
        print("\n6. Generating comprehensive analysis...")
        models.generate_comprehensive_report(df)
        
        # Save enhanced dataset
        output_filename = "enhanced_tax_risk_predictions_with_models.csv"
        df.to_csv(output_filename, index=False)
        print(f"\n7. Enhanced dataset saved as '{output_filename}'")
        
        # Example client assessment
        print("\n" + "="*60)
        print("EXAMPLE CLIENT RISK ASSESSMENT")
        print("="*60)
        
        try:
            # Select a high-risk client for demonstration
            high_risk_clients = df[df.get('High_Audit_Risk', 0) == 1]
            if len(high_risk_clients) > 0:
                sample_client = high_risk_clients.iloc[0]
                
                assessment = models.generate_client_risk_assessment(sample_client, feature_cols)
                
                print(f"\nClient: {sample_client.get('ClientName', 'Sample Client')}")
                print(f"Industry: {sample_client.get('Industry', 'Unknown')}")
                print(f"Turnover: ₹{sample_client.get('Turnover', 0):,.0f}")
                print(f"Deduction Ratio: {sample_client.get('DeductionRatio', 0):.3f}")
                print(f"Total Risk Flags: {sample_client.get('TotalRiskFlags', 0)}")
                
                print(f"\nRisk Assessment:")
                for key, value in assessment.items():
                    if isinstance(value, float):
                        if 'probability' in key:
                            print(f"  {key}: {value:.3f} ({value*100:.1f}%)")
                        elif 'score' in key:
                            print(f"  {key}: {value:.1f}")
                        elif 'amount' in key:
                            print(f"  {key}: ₹{value:,.0f}")
                        else:
                            print(f"  {key}: {value:.3f}")
                    else:
                        print(f"  {key}: {value}")
            
        except Exception as e:
            print(f"Error in example assessment: {e}")
        
        print(f"\n" + "="*60)
        print("MODEL BUILDING COMPLETE!")
        print("All models are now ready for tax risk prediction and assessment.")
        print(f"="*60)
        
        return models, df
        
    except FileNotFoundError:
        print(f"\nError: Dataset file not found: {dataset_path}")
        print("Please run the enhanced data generation script first to create the dataset.")
        return None, None
    
    except Exception as e:
        print(f"\nError during model building: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    models, df = main()