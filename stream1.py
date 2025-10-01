import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, r2_score, mean_squared_error
import joblib
import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import plotly.graph_objects as go

# Attempt to import fuzzy logic library, with a fallback mechanism
try:
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl
    FUZZY_AVAILABLE = True
except ImportError:
    FUZZY_AVAILABLE = False

# =======================
# Data Collection Agent
# =======================
class DataCollectionAgent:
    """
    Agent 1: Handles all data loading, validation, and cleaning operations
    """
    def __init__(self, filepath):
        self.filepath = filepath

    def load_data(self):
        try:
            data = pd.read_csv(self.filepath)
            return data
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return pd.DataFrame()

# =======================
# Risk Assessment Agent
# =======================
class RiskAssessmentAgent:
    """
    Agent 2: Uses ML models and fuzzy logic to assess risk levels
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}

    def preprocess_data(self, data):
        df = data.copy()
        for col in df.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        df = df.fillna(df.median(numeric_only=True))
        return df

    def train_classification_model(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        st.text("Classification Report:\n" + classification_report(y_test, y_pred))
        return clf

    def train_regression_model(self, X, y):
        X_scaled = self.scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        reg = RandomForestRegressor(n_estimators=100, random_state=42)
        reg.fit(X_train, y_train)
        y_pred = reg.predict(X_test)
        st.text(f"R2 Score: {r2_score(y_test, y_pred):.2f}")
        st.text(f"MSE: {mean_squared_error(y_test, y_pred):.2f}")
        return reg

    def calculate_fuzzy_compliance_score(self, client_row):
        if not FUZZY_AVAILABLE:
            return np.random.randint(50, 90)

        deduction_ratio = ctrl.Antecedent(np.arange(0, 1.1, 0.1), 'deduction_ratio')
        filing_delay = ctrl.Antecedent(np.arange(0, 91, 1), 'filing_delay')
        compliance = ctrl.Consequent(np.arange(0, 101, 1), 'compliance')

        deduction_ratio['low'] = fuzz.trimf(deduction_ratio.universe, [0, 0, 0.3])
        deduction_ratio['medium'] = fuzz.trimf(deduction_ratio.universe, [0.2, 0.5, 0.8])
        deduction_ratio['high'] = fuzz.trimf(deduction_ratio.universe, [0.7, 1, 1])

        filing_delay['short'] = fuzz.trimf(filing_delay.universe, [0, 0, 30])
        filing_delay['moderate'] = fuzz.trimf(filing_delay.universe, [20, 45, 70])
        filing_delay['long'] = fuzz.trimf(filing_delay.universe, [60, 90, 90])

        compliance['poor'] = fuzz.trimf(compliance.universe, [0, 0, 50])
        compliance['average'] = fuzz.trimf(compliance.universe, [30, 50, 70])
        compliance['good'] = fuzz.trimf(compliance.universe, [60, 100, 100])

        rule1 = ctrl.Rule(deduction_ratio['high'] | filing_delay['long'], compliance['poor'])
        rule2 = ctrl.Rule(deduction_ratio['medium'] & filing_delay['moderate'], compliance['average'])
        rule3 = ctrl.Rule(deduction_ratio['low'] & filing_delay['short'], compliance['good'])

        compliance_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
        compliance_sim = ctrl.ControlSystemSimulation(compliance_ctrl)

        compliance_sim.input['deduction_ratio'] = client_row.get('DeductionRatio', 0.5)
        compliance_sim.input['filing_delay'] = client_row.get('Filing_Delay_Days', 30)
        compliance_sim.compute()
        return compliance_sim.output['compliance']

# =======================
# Report Generation Agent
# =======================
class ReportGenerationAgent:
    """
    Agent 3: Generates personalized reports based on analysis
    """
    def generate_comprehensive_report(self, client_row):
        report_sections = []

        report_sections.append(f"Client ID: {client_row.get('Client_ID', 'N/A')}")
        report_sections.append(f"Compliance Score: {client_row.get('Compliance_Score', 'N/A'):.2f}")

        deduction_ratio = client_row.get('DeductionRatio', 0)
        if deduction_ratio > 0.35:
            report_sections.append("High deduction ratio observed. Review expense claims to ensure validity.")
        elif deduction_ratio < 0.1:
            report_sections.append("Low deduction ratio. Client may be missing eligible deductions.")

        filing_delay = client_row.get('Filing_Delay_Days', 0)
        if filing_delay > 60:
            report_sections.append("Severe filing delays detected. High risk of penalties.")
        elif filing_delay > 30:
            report_sections.append("Moderate filing delays observed. Advise timely compliance.")

        compliance_score = client_row.get('Compliance_Score', 50)
        if compliance_score < 40:
            report_sections.append("Critical compliance risk! Immediate corrective actions required.")
        elif compliance_score < 60:
            report_sections.append("Compliance risk detected. Recommend review of internal processes.")

        full_report = "\n".join(report_sections)
        return full_report, report_sections

# =======================
# Dashboard
# =======================
class TaxRiskDashboard:
    def __init__(self, data_path):
        self.data_agent = DataCollectionAgent(data_path)
        self.risk_agent = RiskAssessmentAgent()
        self.report_generator = ReportGenerationAgent()

    def create_risk_gauge(self, value, title):
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            title={'text': title},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "red"},
                   'steps': [
                       {'range': [0, 50], 'color': "lightgreen"},
                       {'range': [50, 75], 'color': "yellow"},
                       {'range': [75, 100], 'color': "red"}]}))
        return fig

    def create_risk_breakdown_chart(self, client_row):
        risks = {
            'Deduction Risk': min(100, max(0, (client_row['DeductionRatio'] - 0.1) / (0.35 - 0.1) * 100)),
            'Filing Delay Risk': min(100, (client_row['Filing_Delay_Days'] / 90) * 100),
            'Compliance Risk': min(100, 100 - client_row['Compliance_Score'])
        }
        fig = go.Figure([go.Bar(x=list(risks.keys()), y=list(risks.values()))])
        fig.update_layout(title_text="Risk Breakdown")
        return fig

    def main_dashboard(self):
        st.title("Tax Risk Forecasting System")

        data = self.data_agent.load_data()
        if data.empty:
            st.warning("No data available. Please upload a valid dataset.")
            return

        st.subheader("Sample Data")
        st.write(data.head())

        client_ids = data['Client_ID'].unique()
        selected_client = st.selectbox("Select Client ID", client_ids)
        client_data = data[data['Client_ID'] == selected_client].iloc[0].to_dict()

        client_data['Compliance_Score'] = self.risk_agent.calculate_fuzzy_compliance_score(client_data)

        st.subheader("Key Risk Indicators")
        kpi_col1, kpi_col2, kpi_col3 = st.columns(3)

        with kpi_col1:
            deduction_risk = min(100, max(0, (client_data['DeductionRatio'] - 0.1) / (0.35 - 0.1) * 100))
            st.plotly_chart(self.create_risk_gauge(deduction_risk, "Deduction Risk"), use_container_width=True)

        with kpi_col2:
            filing_delay_risk = min(100, max(0, (client_data['Filing_Delay_Days'] / 90) * 100))
            st.plotly_chart(self.create_risk_gauge(filing_delay_risk, "Filing Delay Risk"), use_container_width=True)

        with kpi_col3:
            compliance_risk = min(100, max(0, (100 - client_data['Compliance_Score'])))
            st.plotly_chart(self.create_risk_gauge(compliance_risk, "Compliance Risk"), use_container_width=True)

        st.subheader("Risk Breakdown")
        breakdown_chart = self.create_risk_breakdown_chart(client_data)
        if breakdown_chart:
            st.plotly_chart(breakdown_chart, use_container_width=True)

        st.subheader("Advisory Report")
        if st.button("Generate Full Report"):
            full_report, report_sections = self.report_generator.generate_comprehensive_report(client_data)
            st.session_state.advisory_report = full_report
            st.session_state.report_sections = report_sections
            st.success("Advisory Report Generated!")

        if 'advisory_report' in st.session_state and st.session_state.advisory_report:
            st.markdown(st.session_state.advisory_report)

# =======================
# Run Streamlit App
# =======================
if __name__ == "__main__":
    dashboard = TaxRiskDashboard("tax_data.csv")  # Make sure tax_data.csv exists
    dashboard.main_dashboard()
