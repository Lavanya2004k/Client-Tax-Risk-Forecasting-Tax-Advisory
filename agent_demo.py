import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# Attempt to import fuzzy logic library, with a fallback mechanism
try:
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
    FUZZY_LOGIC_AVAILABLE = True
except ImportError:
    FUZZY_LOGIC_AVAILABLE = False


class DataCollectionAgent:
    """
    Agent 1: Handles all data loading, validation, and cleaning operations
    """

    def __init__(self):
        self.raw_data = None
        self.clean_data = None
        self.validation_results = {}
        self.encoders = {}

    def load_sample_data(self, file_path):
        """Load CSV data with error handling"""
        try:
            self.raw_data = pd.read_csv(file_path)
            print(f"✅ Data loaded successfully: {self.raw_data.shape}")
            print(f"   Columns: {len(self.raw_data.columns)}")
            print(f"   Records: {len(self.raw_data)}")
            return True
        except FileNotFoundError:
            print(f"❌ File not found: {file_path}")
            return False
        except Exception as e:
            print(f"❌ Error loading data: {str(e)}")
            return False

    def basic_data_validation(self):
        """Perform basic data quality checks"""
        if self.raw_data is None:
            print("❌ No data loaded for validation")
            return False

        self.validation_results = {
            'total_records': len(self.raw_data),
            'total_columns': len(self.raw_data.columns),
            'missing_values': int(self.raw_data.isnull().sum().sum()),
            'duplicate_rows': int(self.raw_data.duplicated().sum()),
            'memory_usage_mb': float(self.raw_data.memory_usage(deep=True).sum() / 1024**2)
        }

        print("📊 Data Validation Results:")
        print(f"   Total Records: {self.validation_results['total_records']:,}")
        print(f"   Total Columns: {self.validation_results['total_columns']}")
        print(f"   Missing Values: {self.validation_results['missing_values']:,}")
        print(f"   Duplicate Rows: {self.validation_results['duplicate_rows']:,}")
        print(f"   Memory Usage: {self.validation_results['memory_usage_mb']:.2f} MB")

        # Check for required columns
        required_columns = ['ClientID', 'Year', 'Turnover', 'TotalRiskFlags']
        missing_columns = [col for col in required_columns if col not in self.raw_data.columns]

        if missing_columns:
            print(f"⚠️ Missing required columns: {missing_columns}")
            return False

        print("✅ Data validation passed")
        return True

    def simple_data_cleaning(self):
        """Clean and prepare data for modeling"""
        if self.raw_data is None:
            print("❌ No data available for cleaning")
            return None

        print("🧹 Starting data cleaning process...")

        # Create a copy for cleaning
        df = self.raw_data.copy()

        # Handle missing values
        print("   Handling missing values...")
        # Forward fill then backward fill for time series data
        df = df.sort_values(['ClientID', 'Year'])
        df = df.fillna(method='ffill').fillna(method='bfill')
        df = df.fillna(0)  # Fill any remaining with 0

        # Encode categorical variables
        print("   Encoding categorical variables...")
        categorical_cols = ['Industry', 'EntityType', 'GrowthPattern', 'BaseSize']
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le

        # Create basic features if not present
        print("   Creating basic features...")

        # Deduction ratio
        if 'DeductionRatio' not in df.columns and 'DeductionsClaimed' in df.columns:
            df['DeductionRatio'] = np.where(df['Turnover'] > 0,
                                            df['DeductionsClaimed'] / df['Turnover'], 0)

        # Sort by client and year for time-based features
        df = df.sort_values(['ClientID', 'Year']).reset_index(drop=True)

        # Create lag features for key metrics
        lag_columns = ['Turnover', 'DeductionRatio', 'TotalRiskFlags']
        for col in lag_columns:
            if col in df.columns:
                df[f'{col}_Lag1'] = df.groupby('ClientID')[col].shift(1)

        # Create growth rate
        if 'Turnover_Growth' not in df.columns:
            df['Turnover_Growth'] = df.groupby('ClientID')['Turnover'].pct_change().fillna(0)

        # Create target variable for next year risk prediction
        df['NextYear_RiskFlags'] = df.groupby('ClientID')['TotalRiskFlags'].shift(-1)
        df['NextYear_HighRisk'] = (df['NextYear_RiskFlags'] > 2).astype(int)

        # Remove rows with missing target values
        df_clean = df.dropna(subset=['NextYear_RiskFlags', 'NextYear_HighRisk'])

        self.clean_data = df_clean

        print(f"✅ Data cleaning completed")
        print(f"   Clean dataset shape: {df_clean.shape}")
        print(f"   Features available: {len(df_clean.columns)}")

        return df_clean

    def get_feature_columns(self):
        """Return list of feature columns for modeling"""
        if self.clean_data is None:
            return []

        exclude_cols = [
            'ClientID', 'Year', 'ClientName', 'NextYear_RiskFlags', 'NextYear_HighRisk',
            'Industry', 'EntityType', 'GrowthPattern', 'BaseSize'  # Original categorical
        ]

        feature_cols = [col for col in self.clean_data.columns
                        if col not in exclude_cols and not col.endswith('_profile')]

        # Guard against non-numeric columns sneaking in
        feature_cols = [c for c in feature_cols if np.issubdtype(self.clean_data[c].dtype, np.number)]
        return feature_cols

    def save_clean_data(self, filename="clean_tax_data.csv"):
        """Save cleaned data to CSV"""
        if self.clean_data is not None:
            self.clean_data.to_csv(filename, index=False)
            print(f"💾 Clean data saved to: {filename}")
        else:
            print("❌ No clean data to save")


class RiskForecastingAgent:
    """
    Agent 2: Handles ML model training and risk predictions
    """

    def __init__(self):
        self.models = {}
        self.model_performance = {}
        self.feature_importance = {}
        self.scaler = StandardScaler()
        self.is_trained = False

    def _safe_train_test_split(self, X, y, test_size=0.2, random_state=42, stratify=True):
        """Handle cases where stratify might fail due to single class."""
        if stratify:
            # If only one class is present, stratify will fail
            if len(np.unique(y)) < 2:
                return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=None)
            else:
                return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
        else:
            return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=None)

    def run_ml_models(self, clean_data, feature_columns):
        """Train multiple ML models on client data"""
        if clean_data is None or len(feature_columns) == 0:
            print("❌ No data or features available for modeling")
            return False

        print("🤖 Training ML models...")

        # Prepare features and targets
        X = clean_data[feature_columns].fillna(0)

        # Target 1: High risk classification (binary)
        y_classification = clean_data['NextYear_HighRisk']

        # Target 2: Risk score regression (continuous)
        y_regression = clean_data['NextYear_RiskFlags']

        print(f"   Features: {X.shape[1]} columns, {X.shape[0]} samples")
        print(f"   Classification target distribution:")
        print(f"     High Risk: {int(y_classification.sum())} ({y_classification.mean()*100:.1f}%)")
        print(f"     Low Risk: {(y_classification==0).sum()} ({(1-y_classification.mean())*100:.1f}%)")

        # Split data — use a single split so classification/regression use same train/test samples
        try:
            X_train, X_test, y_class_train, y_class_test = self._safe_train_test_split(
                X, y_classification, test_size=0.2, random_state=42, stratify=True
            )
        except Exception:
            # Fallback to no stratify
            X_train, X_test, y_class_train, y_class_test = train_test_split(
                X, y_classification, test_size=0.2, random_state=42, stratify=None
            )

        # Align regression targets to the same split by using indices
        if hasattr(y_class_train, 'index'):
            y_reg_train = y_regression.loc[y_class_train.index]
            y_reg_test = y_regression.loc[y_class_test.index]
        else:
            # as fallback convert to arrays (should not normally happen)
            _, _, y_reg_train, y_reg_test = train_test_split(X, y_regression, test_size=0.2, random_state=42)

        # Train Classification Model
        print("   Training Risk Classification Model...")
        clf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            class_weight='balanced_subsample',
            n_jobs=-1
        )
        clf_model.fit(X_train, y_class_train)

        # Evaluate classification
        class_pred = clf_model.predict(X_test)
        class_prob = clf_model.predict_proba(X_test)[:, 1]
        acc = clf_model.score(X_test, y_class_test)
        try:
            class_report = classification_report(y_class_test, class_pred, output_dict=True)
        except Exception:
            class_report = None

        self.models['classification'] = clf_model
        self.feature_importance['classification'] = dict(
            zip(feature_columns, clf_model.feature_importances_)
        )

        print("     Classification Results:")
        print(f"       Accuracy: {acc:.3f}")

        # Train Regression Model
        print("   Training Risk Score Regression Model...")
        reg_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=14,
            random_state=42,
            n_jobs=-1
        )
        # Use same X_train/X_test as classification
        reg_model.fit(X_train, y_reg_train)

        # Evaluate regression
        reg_pred = reg_model.predict(X_test)
        r2 = r2_score(y_reg_test, reg_pred)
        rmse = np.sqrt(mean_squared_error(y_reg_test, reg_pred))

        self.models['regression'] = reg_model
        self.feature_importance['regression'] = dict(
            zip(feature_columns, reg_model.feature_importances_)
        )

        print("     Regression Results:")
        print(f"       R² Score: {r2:.3f}")
        print(f"       RMSE: {rmse:.3f}")

        # Store performance metrics
        self.model_performance = {
            'classification': {
                'accuracy': acc,
                'predictions': class_pred,
                'probabilities': class_prob,
                'report': class_report
            },
            'regression': {
                'r2_score': r2,
                'rmse': rmse,
                'predictions': reg_pred
            }
        }

        self.is_trained = True
        print("✅ ML models trained successfully")
        return True

    def generate_risk_scores(self, client_data, feature_columns):
        """Generate risk scores for specific client data"""
        if not self.is_trained:
            print("❌ Models not trained. Please run run_ml_models() first.")
            return None

        # Prepare client features
        if isinstance(client_data, pd.Series):
            client_features = client_data[feature_columns].fillna(0).values.reshape(1, -1)
        else:
            client_features = client_data[feature_columns].fillna(0).values

        # Generate predictions
        risk_scores = {}

        # Classification predictions
        if 'classification' in self.models:
            high_risk_prob = self.models['classification'].predict_proba(client_features)[0][1]
            high_risk_pred = self.models['classification'].predict(client_features)[0]

            risk_scores['high_risk_probability'] = float(high_risk_prob)
            risk_scores['high_risk_prediction'] = bool(high_risk_pred)
            risk_scores['risk_level'] = 'High' if high_risk_prob > 0.5 else 'Low'

        # Regression predictions
        if 'regression' in self.models:
            risk_score = float(self.models['regression'].predict(client_features)[0])
            risk_scores['predicted_risk_score'] = max(0.0, risk_score)

        return risk_scores

    def create_predictions_next_year(self, clean_data, feature_columns):
        """Create predictions for all clients for next year"""
        if not self.is_trained:
            print("❌ Models not trained")
            return None

        print("🔮 Generating next year predictions for all clients...")

        # Get most recent year data for each client
        latest_idx = clean_data.groupby('ClientID')['Year'].idxmax()
        latest_data = clean_data.loc[latest_idx].reset_index(drop=True)

        predictions = []
        for _, client_row in latest_data.iterrows():
            client_id = client_row['ClientID']
            client_name = client_row.get('ClientName', f'Client_{client_id}')

            # Generate risk scores
            risk_scores = self.generate_risk_scores(client_row, feature_columns)

            if risk_scores:
                prediction = {
                    'ClientID': client_id,
                    'ClientName': client_name,
                    'Current_Year': int(client_row.get('Year', 2023)),
                    'Prediction_Year': int(client_row.get('Year', 2023)) + 1,
                    **risk_scores
                }
                predictions.append(prediction)

        predictions_df = pd.DataFrame(predictions)
        print(f"✅ Generated predictions for {len(predictions_df)} clients")

        return predictions_df

    def get_top_risk_factors(self, model_type='classification', top_n=10):
        """Get most important risk factors from models"""
        if model_type not in self.feature_importance:
            return []

        importance_dict = self.feature_importance[model_type]
        sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)

        print(f"🔍 Top {top_n} Risk Factors ({model_type}):")
        for i, (feature, importance) in enumerate(sorted_features[:top_n], 1):
            print(f"   {i:2d}. {feature:<30} {importance:.4f}")

        return sorted_features[:top_n]


class AdvisoryAgent:
    """
    Agent 3: Generates insights and recommendations from ML outputs
    """

    def __init__(self):
        self.insights = {}
        self.recommendations = {}

    def take_ml_outputs(self, predictions_df, model_performance, feature_importance):
        """Process ML model outputs for advisory generation"""
        if predictions_df is None or len(predictions_df) == 0:
            print("❌ No predictions available for advisory")
            return False

        print("📊 Processing ML outputs for advisory...")

        self.ml_outputs = {
            'predictions': predictions_df,
            'performance': model_performance,
            'feature_importance': feature_importance
        }

        # Basic statistics
        total_clients = len(predictions_df)
        high_risk_clients = len(predictions_df[predictions_df['high_risk_prediction'] == True])
        avg_risk_score = predictions_df['predicted_risk_score'].mean() if 'predicted_risk_score' in predictions_df.columns else 0.0

        print(f"   Total clients analyzed: {total_clients}")
        print(f"   High risk clients: {high_risk_clients} ({high_risk_clients/total_clients*100:.1f}%)")
        print(f"   Average risk score: {avg_risk_score:.2f}")

        return True

    def generate_llm_powered_insights(self):
        """Generate intelligent insights from the ML results"""
        if not hasattr(self, 'ml_outputs'):
            print("❌ No ML outputs available for insights")
            return {}

        print("💡 Generating intelligent insights...")

        predictions_df = self.ml_outputs['predictions']

        # Portfolio-level insights
        portfolio_insights = {
            'total_clients': len(predictions_df),
            'risk_distribution': {
                'high_risk': int((predictions_df['high_risk_prediction'] == True).sum()),
                'low_risk': int((predictions_df['high_risk_prediction'] == False).sum()),
                'high_risk_percentage': float((predictions_df['high_risk_prediction'].sum() / len(predictions_df)) * 100)
            },
            'risk_score_stats': {
                'average': float(predictions_df['predicted_risk_score'].mean()),
                'median': float(predictions_df['predicted_risk_score'].median()),
                'max': float(predictions_df['predicted_risk_score'].max()),
                'min': float(predictions_df['predicted_risk_score'].min())
            }
        }

        # Client-specific insights
        client_insights = []

        # Focus on high-risk clients
        high_risk_clients = predictions_df[predictions_df['high_risk_prediction'] == True].copy()
        high_risk_clients = high_risk_clients.sort_values('predicted_risk_score', ascending=False)

        for _, client in high_risk_clients.iterrows():
            insight = {
                'client_id': int(client['ClientID']),
                'client_name': client['ClientName'],
                'risk_level': 'High',
                'risk_probability': float(client['high_risk_probability']),
                'predicted_score': float(client['predicted_risk_score']),
                'priority': self._calculate_priority(client),
                'key_concerns': self._identify_concerns(client)
            }
            client_insights.append(insight)

        self.insights = {
            'portfolio': portfolio_insights,
            'clients': client_insights,
            'generated_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        print(f"✅ Generated insights for {len(client_insights)} high-risk clients")
        return self.insights

    def _calculate_priority(self, client_row):
        """Calculate client priority based on risk factors"""
        risk_prob = client_row['high_risk_probability']
        risk_score = client_row['predicted_risk_score']

        if risk_prob > 0.8 and risk_score > 4:
            return 'Critical'
        elif risk_prob > 0.6 and risk_score > 3:
            return 'High'
        elif risk_prob > 0.4 or risk_score > 2:
            return 'Medium'
        else:
            return 'Low'

    def _identify_concerns(self, client_row):
        """Identify specific concerns for a client"""
        concerns = []

        risk_prob = client_row['high_risk_probability']
        risk_score = client_row['predicted_risk_score']

        if risk_prob > 0.7:
            concerns.append("High probability of audit risk")
        if risk_score > 3:
            concerns.append("Multiple risk flags expected")
        if risk_prob > 0.5 and risk_score > 2:
            concerns.append("Compliance issues likely")

        return concerns if concerns else ["General risk monitoring needed"]

    def format_recommendations(self):
        """Generate formatted recommendations based on insights"""
        if not hasattr(self, 'insights') or not self.insights:
            print("❌ No insights available for recommendations")
            return {}

        print("📋 Formatting recommendations...")

        recommendations = {
            'portfolio_recommendations': [
                f"Immediate review required for {self.insights['portfolio']['risk_distribution']['high_risk']} high-risk clients",
                f"Implement enhanced monitoring for clients with risk scores > 3.0",
                f"Consider risk-based pricing for {self.insights['portfolio']['risk_distribution']['high_risk_percentage']:.1f}% of portfolio",
                "Develop automated early warning system based on identified risk factors"
            ],
            'client_recommendations': {}
        }

        # Generate specific recommendations for each high-risk client
        for client in self.insights['clients'][:10]:  # Limit to top 10 for brevity
            client_recs = []

            if client['priority'] == 'Critical':
                client_recs.extend([
                    "🚨 URGENT: Immediate compliance review required",
                    "📞 Schedule meeting within 48 hours",
                    "📋 Comprehensive documentation audit needed"
                ])
            elif client['priority'] == 'High':
                client_recs.extend([
                    "⚠️ Priority review within 1 week",
                    "📊 Enhanced monitoring recommended",
                    "💼 Consider specialized advisory services"
                ])
            else:
                client_recs.extend([
                    "📅 Quarterly review recommended",
                    "📈 Monitor key risk indicators",
                    "📚 Provide additional compliance guidance"
                ])

            recommendations['client_recommendations'][client['client_name']] = client_recs

        self.recommendations = recommendations
        print(f"✅ Generated recommendations for portfolio and {len(recommendations['client_recommendations'])} clients")

        return recommendations

    def generate_advisory_report(self, output_file="tax_advisory_report.txt"):
        """Generate comprehensive advisory report"""
        if not hasattr(self, 'insights') or not hasattr(self, 'recommendations'):
            print("❌ Missing insights or recommendations for report generation")
            return False

        print("📄 Generating comprehensive advisory report...")

        report_lines = [
            "=" * 80,
            "TAX RISK FORECASTING & ADVISORY REPORT",
            "=" * 80,
            f"Generated: {self.insights['generated_at']}",
            "",
            "EXECUTIVE SUMMARY",
            "-" * 40,
            f"Total Clients Analyzed: {self.insights['portfolio']['total_clients']:,}",
            f"High Risk Clients: {self.insights['portfolio']['risk_distribution']['high_risk']} ({self.insights['portfolio']['risk_distribution']['high_risk_percentage']:.1f}%)",
            f"Average Risk Score: {self.insights['portfolio']['risk_score_stats']['average']:.2f}",
            "",
            "PORTFOLIO RECOMMENDATIONS",
            "-" * 40
        ]

        for i, rec in enumerate(self.recommendations['portfolio_recommendations'], 1):
            report_lines.append(f"{i}. {rec}")

        report_lines.extend([
            "",
            "HIGH RISK CLIENTS SUMMARY",
            "-" * 40
        ])

        for client in self.insights['clients'][:10]:
            report_lines.extend([
                f"Client: {client['client_name']}",
                f"  Risk Probability: {client['risk_probability']:.1%}",
                f"  Predicted Score: {client['predicted_score']:.2f}",
                f"  Priority: {client['priority']}",
                f"  Concerns: {', '.join(client['key_concerns'])}",
                ""
            ])

        report_lines.extend([
            "CLIENT-SPECIFIC RECOMMENDATIONS",
            "-" * 40
        ])

        for client_name, recs in list(self.recommendations['client_recommendations'].items())[:5]:
            report_lines.append(f"\n{client_name}:")
            for rec in recs:
                report_lines.append(f"  • {rec}")

        report_lines.extend([
            "",
            "=" * 80,
            "End of Report"
        ])

        # Write to file
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(report_lines))
            print(f"📄 Advisory report saved to: {output_file}")
            return True
        except Exception as e:
            print(f"❌ Error saving report: {e}")
            return False


class TaxRiskForecastingSystem:
    """
    Main orchestrator class that coordinates all three agents
    """

    def __init__(self):
        self.data_agent = DataCollectionAgent()
        self.forecasting_agent = RiskForecastingAgent()
        self.advisory_agent = AdvisoryAgent()

    def run_complete_pipeline(self, data_file_path):
        """Execute the complete tax risk forecasting pipeline"""
        print("🚀 Starting Tax Risk Forecasting System")
        print("=" * 80)

        # STEP 1: Data Collection Agent
        print("\n📥 STEP 1: DATA COLLECTION & PREPARATION")
        print("-" * 50)

        if not self.data_agent.load_sample_data(data_file_path):
            return False

        if not self.data_agent.basic_data_validation():
            return False

        clean_data = self.data_agent.simple_data_cleaning()
        if clean_data is None:
            return False

        feature_columns = self.data_agent.get_feature_columns()
        print(f"   Available features: {len(feature_columns)}")

        # STEP 2: Risk Forecasting Agent
        print("\n🤖 STEP 2: ML MODEL TRAINING & RISK PREDICTION")
        print("-" * 50)

        if not self.forecasting_agent.run_ml_models(clean_data, feature_columns):
            return False

        predictions_df = self.forecasting_agent.create_predictions_next_year(clean_data, feature_columns)
        if predictions_df is None:
            return False

        self.forecasting_agent.get_top_risk_factors()

        # STEP 3: Advisory Agent
        print("\n💡 STEP 3: ADVISORY INSIGHTS & RECOMMENDATIONS")
        print("-" * 50)

        if not self.advisory_agent.take_ml_outputs(
            predictions_df,
            self.forecasting_agent.model_performance,
            self.forecasting_agent.feature_importance
        ):
            return False

        insights = self.advisory_agent.generate_llm_powered_insights()
        self.advisory_agent.format_recommendations()

        # Generate final report
        if self.advisory_agent.generate_advisory_report():
            print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
            print("=" * 80)

            # Summary statistics
            print(f"\nSUMMARY:")
            print(f"📊 Data processed: {len(clean_data):,} records")
            print(f"🎯 Clients analyzed: {len(predictions_df):,}")
            print(f"⚠️ High risk clients: {insights['portfolio']['risk_distribution']['high_risk']}")
            print(f"📄 Report generated: tax_advisory_report.txt")

            return True

        return False


def _get_fuzzy_compliance_system():
    """
    Initializes and returns a fuzzy control system for compliance scoring.
    Returns a ControlSystemSimulation (or None if scikit-fuzzy not available).
    """
    if not FUZZY_LOGIC_AVAILABLE:
        return None

    # Define Antecedents (Inputs)
    filing_delay = ctrl.Antecedent(np.arange(0, 61, 1), 'filing_delay')
    penalty_amount = ctrl.Antecedent(np.arange(0, 2001, 1), 'penalty_amount')
    risk_flags = ctrl.Antecedent(np.arange(0, 7, 1), 'risk_flags')

    # Define Consequent (Output)
    compliance_score = ctrl.Consequent(np.arange(40, 101, 1), 'compliance_score')

    # Membership Functions for Inputs
    filing_delay.automf(names=['low', 'medium', 'high'])
    penalty_amount.automf(names=['low', 'medium', 'high'])
    risk_flags.automf(names=['low', 'medium', 'high'])

    # Custom Membership Functions for Output
    compliance_score['poor'] = fuzz.trimf(compliance_score.universe, [40, 50, 65])
    compliance_score['average'] = fuzz.trimf(compliance_score.universe, [60, 75, 85])
    compliance_score['good'] = fuzz.trimf(compliance_score.universe, [80, 90, 100])

    # Define Fuzzy Rules
    rule1 = ctrl.Rule(filing_delay['high'] | penalty_amount['high'] | risk_flags['high'], compliance_score['poor'])
    rule2 = ctrl.Rule(risk_flags['medium'] & (filing_delay['medium'] | penalty_amount['medium']), compliance_score['average'])
    rule3 = ctrl.Rule(filing_delay['low'] & penalty_amount['low'] & risk_flags['low'], compliance_score['good'])
    rule4 = ctrl.Rule(risk_flags['medium'], compliance_score['average'])

    compliance_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4])
    return ctrl.ControlSystemSimulation(compliance_ctrl)


def create_demo_data():
    """Create minimal demo data for testing with logical interdependencies."""
    np.random.seed(42)
    print("   -> Generating demo data with logical interdependencies...")

    data = []
    client_profiles = {}

    for client_id in range(1, 41):  # 40 clients for a richer dataset
        # 1. ASSIGN A PERSISTENT PROFILE TO EACH CLIENT
        base_size = np.random.choice(['Small', 'Medium', 'Large'])
        growth_pattern = np.random.choice(['Stable', 'Growing', 'Volatile'])

        client_profiles[client_id] = {
            'Industry': np.random.choice(['IT', 'Manufacturing', 'Retail']),
            'EntityType': np.random.choice(['Private Limited', 'LLP']),
            'BaseSize': base_size,
            'GrowthPattern': growth_pattern,
            'is_delinquent': np.random.choice([True, False], p=[0.3, 0.7])
        }

        turnover_ranges = {
            'Small': (1_000_000, 5_000_000),
            'Medium': (5_000_001, 25_000_000),
            'Large': (25_000_001, 80_000_000)
        }
        growth_factors = {
            'Stable': (0.98, 1.05),
            'Growing': (1.05, 1.25),
            'Volatile': (0.80, 1.40)
        }

        previous_turnover = 0

        for year in [2021, 2022, 2023]:
            profile = client_profiles[client_id]

            # 2. CALCULATE YEAR-OVER-YEAR FINANCIALS
            if year == 2021:
                turnover = np.random.uniform(*turnover_ranges[profile['BaseSize']])
            else:
                growth = np.random.uniform(*growth_factors[profile['GrowthPattern']])
                turnover = previous_turnover * growth

            deduction_ratio = np.random.uniform(0.60, 0.95)
            deductions_claimed = turnover * deduction_ratio

            # 3. CALCULATE RISK FACTORS LOGICALLY
            filing_delay_days = 0
            penalty_amount = 0.0
            if profile['is_delinquent'] and np.random.rand() > 0.25:
                filing_delay_days = np.random.randint(1, 60)
                penalty_amount = float(filing_delay_days * np.random.uniform(15, 25))

            risk_flags = 0
            if deduction_ratio > 0.88:
                risk_flags += np.random.randint(1, 3)
            if filing_delay_days > 15:
                risk_flags += 1
            if penalty_amount > 500:
                risk_flags += 1
            if profile['GrowthPattern'] == 'Volatile' and year > 2021:
                if previous_turnover > 0 and not (0.9 < (turnover / previous_turnover) < 1.2):
                    risk_flags += 1

            record = {
                'ClientID': client_id,
                'ClientName': f'Demo Client {client_id}',
                'Year': year,
                'Industry': profile['Industry'],
                'EntityType': profile['EntityType'],
                'GrowthPattern': profile['GrowthPattern'],
                'BaseSize': profile['BaseSize'],
                'Turnover': float(turnover),
                'DeductionsClaimed': float(deductions_claimed),
                'TotalRiskFlags': int(min(risk_flags, 5)),
                'Filing_Delay_Days': int(filing_delay_days),
                'Penalty_Amount': float(penalty_amount),
            }
            previous_turnover = turnover
            data.append(record)

    df = pd.DataFrame(data)
    df['DeductionRatio'] = np.where(df['Turnover'] > 0, df['DeductionsClaimed'] / df['Turnover'], 0)

    # Calculate compliance score using Fuzzy Logic or fallback
    compliance_simulation = _get_fuzzy_compliance_system()
    if compliance_simulation:
        print("   -> Fuzzy logic system enabled for compliance scoring.")
        scores = []
        # Important: use a fresh simulation per row to avoid internal state issues
        for _, row in df.iterrows():
            sim = _get_fuzzy_compliance_system()
            sim.input['filing_delay'] = float(row['Filing_Delay_Days'])
            sim.input['penalty_amount'] = float(row['Penalty_Amount'])
            sim.input['risk_flags'] = float(row['TotalRiskFlags'])
            sim.compute()
            scores.append(float(sim.output['compliance_score']))
        df['Compliance_Score'] = scores
    else:
        print("     Warning: `scikit-fuzzy` not found. Compliance scores will be random.")
        print("       Install with: pip install scikit-fuzzy")
        # Fallback: bounded random (deterministic given seed)
        df['Compliance_Score'] = np.round(np.random.uniform(40, 95, size=len(df)), 2)

    return df


def main():
    """Main execution function with error handling"""

    # Initialize the system
    system = TaxRiskForecastingSystem()

    # Try different possible file paths
    possible_files = [
        "enhanced_synthetic_tax_data.csv",
        "prepared_tax_risk_dataset.csv"
    ]

    file_found = False
    for file_path in possible_files:
        try:
            # Test if file exists and is readable
            pd.read_csv(file_path, nrows=5)
            print(f"✅ Found data file: {file_path}")

            # Run the complete pipeline
            if system.run_complete_pipeline(file_path):
                print("\n🎯 NEXT STEPS:")
                print("1. Review the generated advisory report 'tax_advisory_report.txt'")
                print("2. Contact high-risk clients for immediate review.")
                print("3. Implement recommended monitoring procedures.")

                file_found = True
                break
            else:
                print("❌ Pipeline execution failed")

        except FileNotFoundError:
            continue
        except Exception as e:
            print(f"❌ An error occurred with {file_path}: {str(e)}")
            continue

    if not file_found:
        print("\n❌ No suitable data file found.")
        print("   Running the system with logically generated demo data...")

        # Create demo data for testing
        demo_data = create_demo_data()
        demo_file = "demo_tax_data.csv"
        demo_data.to_csv(demo_file, index=False)
        print(f"\n💡 Created demo data file: {demo_file}")

        # Re-run the pipeline with the new demo data
        if system.run_complete_pipeline(demo_file):
            print("\n🎯 NEXT STEPS:")
            print("1. Review the generated advisory report 'tax_advisory_report.txt'")
            print("2. Contact high-risk clients for immediate review.")
            print("3. Implement recommended monitoring procedures.")
        else:
            print("❌ Pipeline execution failed with demo data.")


if __name__ == "__main__":
    main()
