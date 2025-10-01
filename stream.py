import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io
import sys
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Custom CSS for better styling
st.set_page_config(
    page_title="Tax Risk Management System",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 2rem;
        border-bottom: 3px solid #1f4e79;
        padding-bottom: 1rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a24 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #feca57 0%, #ff9ff3 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #48dbfb 0%, #0abde3 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    
    .sidebar-info {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f4e79;
    }
</style>
""", unsafe_allow_html=True)

class TaxRiskStreamlitApp:
    def __init__(self):
        self.load_sample_data()
        self.initialize_session_state()
    
    def load_sample_data(self):
        """Load or generate sample data for the prototype"""
        try:
            # Try to load existing data
            self.df = pd.read_csv("enhanced_synthetic_tax_data.csv")
            self.sample_loaded = True
        except FileNotFoundError:
            # Generate sample data if file doesn't exist
            self.generate_sample_data()
            self.sample_loaded = False
        
        # Process data for visualization
        self.prepare_data()
    
    def generate_sample_data(self):
        """Generate sample data for demonstration"""
        np.random.seed(42)
        
        # Sample clients
        client_names = [
            "Rajesh Industries", "Mumbai Traders", "Delhi Electronics", 
            "Chennai Software", "Bangalore Textiles", "Kolkata Steel",
            "Hyderabad Pharma", "Pune Automotive", "Ahmedabad Chemicals",
            "Jaipur Handicrafts", "Kochi Spices", "Lucknow Foods"
        ]
        
        industries = [
            "Manufacturing", "Trading", "Electronics", "Software",
            "Textiles", "Steel", "Pharmaceuticals", "Automotive",
            "Chemicals", "Handicrafts", "Agriculture", "Food Processing"
        ]
        
        data = []
        for i, (client, industry) in enumerate(zip(client_names, industries), 1):
            for year in [2021, 2022, 2023]:
                # Generate realistic financial data
                base_turnover = np.random.uniform(50000000, 500000000)  # 5Cr to 50Cr
                growth_factor = np.random.uniform(0.95, 1.15)
                turnover = base_turnover * (growth_factor ** (year - 2021))
                
                deduction_ratio = np.random.uniform(0.15, 0.45)
                risk_flags = np.random.poisson(2)
                compliance_score = np.random.uniform(60, 95)
                
                data.append({
                    'ClientID': i,
                    'ClientName': client,
                    'Year': year,
                    'Industry': industry,
                    'Turnover': turnover,
                    'DeductionRatio': deduction_ratio,
                    'TotalRiskFlags': risk_flags,
                    'Compliance_Score': compliance_score,
                    'CashTransactionRatio': np.random.uniform(0.05, 0.25),
                    'Filing_Delay_Days': np.random.poisson(10),
                    'Penalty_Amount': np.random.exponential(5000),
                    'Management_Quality': np.random.uniform(0.4, 0.9),
                    'EntityType': np.random.choice(['Private Limited', 'LLP', 'Partnership']),
                    'Documentation_Score': np.random.uniform(70, 95)
                })
        
        self.df = pd.DataFrame(data)
    
    def prepare_data(self):
        """Prepare data for analysis and visualization"""
        # Calculate risk levels
        def calculate_risk_level(row):
            risk_score = (
                (row['DeductionRatio'] > 0.3) * 20 +
                (row['TotalRiskFlags'] > 2) * 25 +
                (row['Compliance_Score'] < 70) * 30 +
                (row['CashTransactionRatio'] > 0.2) * 15 +
                (row['Filing_Delay_Days'] > 30) * 10
            )
            
            if risk_score >= 60:
                return 'High'
            elif risk_score >= 30:
                return 'Medium'
            else:
                return 'Low'
        
        self.df['Risk_Level'] = self.df.apply(calculate_risk_level, axis=1)
        
        # Calculate audit probability (mock ML model output)
        def calculate_audit_probability(row):
            prob = (
                row['DeductionRatio'] * 0.3 +
                min(row['TotalRiskFlags'] / 5, 1) * 0.25 +
                (1 - row['Compliance_Score'] / 100) * 0.25 +
                row['CashTransactionRatio'] * 0.2
            )
            return min(max(prob, 0), 1)
        
        self.df['Audit_Probability'] = self.df.apply(calculate_audit_probability, axis=1)
        
        # Get latest data for each client
        self.latest_data = self.df[self.df['Year'] == self.df['Year'].max()].copy()
    
    def initialize_session_state(self):
        """Initialize session state variables"""
        if 'selected_client' not in st.session_state:
            st.session_state.selected_client = None
        if 'analysis_run' not in st.session_state:
            st.session_state.analysis_run = False
        if 'report_generated' not in st.session_state:
            st.session_state.report_generated = False
    
    def render_sidebar(self):
        """Render sidebar with navigation and client selection"""
        st.sidebar.markdown("""
        <div class="sidebar-info">
            <h3>🏛️ Tax Risk Management</h3>
            <p>Advanced AI-powered tax risk assessment and advisory system</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.sidebar.markdown("---")
        
        # Navigation
        page = st.sidebar.radio(
            "Navigation",
            ["Dashboard", "Client Analysis", "Risk Reports", "Portfolio Overview"]
        )
        
        st.sidebar.markdown("---")
        
        # Client Selection
        st.sidebar.subheader("Client Selection")
        client_options = ['Select Client...'] + list(self.latest_data['ClientName'].values)
        
        selected_client_name = st.sidebar.selectbox(
            "Choose Client:",
            client_options,
            key="client_selector"
        )
        
        if selected_client_name != 'Select Client...':
            st.session_state.selected_client = selected_client_name
            client_info = self.latest_data[
                self.latest_data['ClientName'] == selected_client_name
            ].iloc[0]
            
            st.sidebar.markdown("**Client Info:**")
            st.sidebar.write(f"Industry: {client_info['Industry']}")
            st.sidebar.write(f"Turnover: ₹{client_info['Turnover']/10000000:.1f} Cr")
            st.sidebar.write(f"Risk Level: {client_info['Risk_Level']}")
        
        st.sidebar.markdown("---")
        st.sidebar.markdown("**System Status:**")
        st.sidebar.success("✅ Models Loaded")
        st.sidebar.info(f"📊 {len(self.latest_data)} Clients")
        st.sidebar.info(f"📅 Updated: {datetime.now().strftime('%Y-%m-%d')}")
        
        return page
    
    def render_dashboard(self):
        """Render main dashboard"""
        st.markdown('<h1 class="main-header">Tax Risk Management Dashboard</h1>', 
                   unsafe_allow_html=True)
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_clients = len(self.latest_data)
            st.markdown(f"""
            <div class="metric-card">
                <h3>{total_clients}</h3>
                <p>Total Clients</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            high_risk_count = len(self.latest_data[self.latest_data['Risk_Level'] == 'High'])
            st.markdown(f"""
            <div class="metric-card">
                <h3>{high_risk_count}</h3>
                <p>High Risk Clients</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            avg_compliance = self.latest_data['Compliance_Score'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h3>{avg_compliance:.1f}%</h3>
                <p>Avg Compliance Score</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            total_portfolio = self.latest_data['Turnover'].sum()
            st.markdown(f"""
            <div class="metric-card">
                <h3>₹{total_portfolio/10000000:.0f}Cr</h3>
                <p>Portfolio Value</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Risk Distribution Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Risk Level Distribution")
            risk_counts = self.latest_data['Risk_Level'].value_counts()
            
            fig = go.Figure(data=[
                go.Pie(
                    labels=risk_counts.index,
                    values=risk_counts.values,
                    marker_colors=['#ff6b6b', '#feca57', '#48dbfb'],
                    hole=0.4
                )
            ])
            fig.update_layout(
                title="Client Risk Distribution",
                height=400,
                showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Industry Risk Analysis")
            industry_risk = self.latest_data.groupby('Industry').agg({
                'Audit_Probability': 'mean',
                'ClientName': 'count'
            }).round(3)
            industry_risk.columns = ['Avg Risk Score', 'Client Count']
            industry_risk = industry_risk.sort_values('Avg Risk Score', ascending=True)
            
            fig = px.bar(
                x=industry_risk['Avg Risk Score'],
                y=industry_risk.index,
                orientation='h',
                title="Average Risk Score by Industry",
                color=industry_risk['Avg Risk Score'],
                color_continuous_scale=['green', 'yellow', 'red']
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Recent Alerts
        st.subheader("Recent Risk Alerts")
        high_risk_clients = self.latest_data[
            self.latest_data['Risk_Level'] == 'High'
        ].nlargest(5, 'Audit_Probability')
        
        for _, client in high_risk_clients.iterrows():
            risk_class = f"risk-{client['Risk_Level'].lower()}"
            st.markdown(f"""
            <div class="{risk_class}">
                <strong>🚨 {client['ClientName']}</strong> - {client['Industry']}<br>
                Risk Score: {client['Audit_Probability']:.2%} | 
                Compliance: {client['Compliance_Score']:.1f}% |
                Deduction Ratio: {client['DeductionRatio']:.2%}
            </div>
            """, unsafe_allow_html=True)
    
    def render_client_analysis(self):
        """Render client-specific analysis page"""
        st.markdown('<h1 class="main-header">Client Risk Analysis</h1>', 
                   unsafe_allow_html=True)
        
        if not st.session_state.selected_client:
            st.warning("Please select a client from the sidebar to begin analysis.")
            return
        
        client_name = st.session_state.selected_client
        client_data = self.df[self.df['ClientName'] == client_name]
        latest_client = client_data.iloc[-1]
        
        # Client Header
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            st.markdown(f"### {client_name}")
            st.write(f"**Industry:** {latest_client['Industry']}")
            st.write(f"**Entity Type:** {latest_client['EntityType']}")
        
        with col2:
            risk_class = f"risk-{latest_client['Risk_Level'].lower()}"
            st.markdown(f"""
            <div class="{risk_class}">
                <h3>Risk Level</h3>
                <h2>{latest_client['Risk_Level']}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.metric(
                "Audit Probability",
                f"{latest_client['Audit_Probability']:.1%}",
                delta=f"{(latest_client['Audit_Probability']-0.3):.1%}"
            )
        
        st.markdown("---")
        
        # Run Analysis Button
        if st.button("🔍 Run Comprehensive Risk Analysis", type="primary", use_container_width=True):
            with st.spinner("Running AI-powered risk analysis..."):
                import time
                time.sleep(2)  # Simulate analysis time
                st.session_state.analysis_run = True
                st.success("Analysis completed successfully!")
        
        if st.session_state.analysis_run:
            # Financial Trends
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Financial Trends")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=client_data['Year'],
                    y=client_data['Turnover']/10000000,
                    mode='lines+markers',
                    name='Turnover (₹Cr)',
                    line=dict(color='blue', width=3)
                ))
                fig.update_layout(
                    title="Revenue Trend",
                    xaxis_title="Year",
                    yaxis_title="Turnover (₹Cr)",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Risk Evolution")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=client_data['Year'],
                    y=client_data['TotalRiskFlags'],
                    mode='lines+markers',
                    name='Risk Flags',
                    line=dict(color='red', width=3)
                ))
                fig.add_trace(go.Scatter(
                    x=client_data['Year'],
                    y=client_data['Compliance_Score']/10,
                    mode='lines+markers',
                    name='Compliance Score/10',
                    line=dict(color='green', width=3)
                ))
                fig.update_layout(
                    title="Risk Indicators Over Time",
                    xaxis_title="Year",
                    yaxis_title="Score",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Risk Factor Breakdown
            st.subheader("Risk Factor Analysis")
            
            risk_factors = {
                'Deduction Ratio': min(latest_client['DeductionRatio'] * 2, 1),
                'Cash Transactions': latest_client['CashTransactionRatio'] * 3,
                'Filing Delays': min(latest_client['Filing_Delay_Days'] / 30, 1),
                'Compliance Issues': (100 - latest_client['Compliance_Score']) / 100,
                'Documentation': (100 - latest_client['Documentation_Score']) / 100
            }
            
            fig = go.Figure(go.Bar(
                x=list(risk_factors.keys()),
                y=list(risk_factors.values()),
                marker_color=['red' if v > 0.6 else 'orange' if v > 0.3 else 'green' 
                             for v in risk_factors.values()]
            ))
            fig.update_layout(
                title="Individual Risk Factor Contributions",
                yaxis_title="Risk Score (0-1)",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Predictions
            st.subheader("AI Predictions & Recommendations")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                next_year_risk = min(latest_client['Audit_Probability'] * 1.1, 1)
                st.metric(
                    "Next Year Audit Risk",
                    f"{next_year_risk:.1%}",
                    delta=f"{(next_year_risk - latest_client['Audit_Probability']):.1%}"
                )
            
            with col2:
                penalty_risk = latest_client['Penalty_Amount'] * (1 + latest_client['Audit_Probability'])
                st.metric(
                    "Estimated Penalty Risk",
                    f"₹{penalty_risk:,.0f}",
                    delta="Based on risk factors"
                )
            
            with col3:
                compliance_trend = "Improving" if latest_client['Compliance_Score'] > 80 else "Needs Attention"
                st.metric(
                    "Compliance Trend",
                    compliance_trend,
                    delta=f"Score: {latest_client['Compliance_Score']:.1f}"
                )
    
    def render_risk_reports(self):
        """Render risk reports page"""
        st.markdown('<h1 class="main-header">AI-Generated Risk Reports</h1>', 
                   unsafe_allow_html=True)
        
        if not st.session_state.selected_client:
            st.warning("Please select a client from the sidebar to generate reports.")
            return
        
        client_name = st.session_state.selected_client
        client_data = self.df[self.df['ClientName'] == client_name]
        latest_client = client_data.iloc[-1]
        
        # Generate Report Button
        if st.button("📄 Generate AI Advisory Report", type="primary", use_container_width=True):
            with st.spinner("Generating comprehensive risk report using AI..."):
                import time
                time.sleep(3)  # Simulate report generation
                st.session_state.report_generated = True
                st.success("Report generated successfully!")
        
        if st.session_state.report_generated:
            # Executive Summary
            st.subheader("📋 Executive Summary")
            
            risk_level = latest_client['Risk_Level']
            if risk_level == 'High':
                summary_color = "🔴"
                summary_text = "requires immediate attention"
            elif risk_level == 'Medium':
                summary_color = "🟡"
                summary_text = "shows moderate risk factors"
            else:
                summary_color = "🟢"
                summary_text = "maintains good compliance"
            
            st.markdown(f"""
            **{summary_color} Risk Assessment:** {client_name} {summary_text} with an audit probability of 
            {latest_client['Audit_Probability']:.1%}. The client operates in the {latest_client['Industry']} 
            industry with annual turnover of ₹{latest_client['Turnover']/10000000:.1f} crores.
            """)
            
            # Key Findings
            st.subheader("🔍 Key Findings")
            
            findings = []
            
            if latest_client['DeductionRatio'] > 0.3:
                findings.append(f"⚠️ **High Deduction Ratio**: {latest_client['DeductionRatio']:.1%} exceeds industry norms")
            
            if latest_client['TotalRiskFlags'] > 2:
                findings.append(f"🚩 **Multiple Risk Flags**: {latest_client['TotalRiskFlags']} risk indicators identified")
            
            if latest_client['Compliance_Score'] < 70:
                findings.append(f"📉 **Compliance Issues**: Score of {latest_client['Compliance_Score']:.1f}% needs improvement")
            
            if latest_client['Filing_Delay_Days'] > 30:
                findings.append(f"⏰ **Filing Delays**: Average delay of {latest_client['Filing_Delay_Days']:.0f} days")
            
            if not findings:
                findings.append("✅ **Good Compliance**: No major risk factors identified")
            
            for finding in findings:
                st.markdown(finding)
            
            # Recommendations
            st.subheader("💡 Strategic Recommendations")
            
            recommendations = []
            
            if latest_client['Risk_Level'] == 'High':
                recommendations.extend([
                    "🚨 **Immediate Action Required**: Schedule comprehensive compliance review within 48 hours",
                    "📋 **Documentation Audit**: Review and strengthen supporting documentation for all major deductions",
                    "⚖️ **Legal Consultation**: Engage tax specialist for risk mitigation strategies",
                    "📊 **Monthly Monitoring**: Implement enhanced monitoring and reporting protocols"
                ])
            elif latest_client['Risk_Level'] == 'Medium':
                recommendations.extend([
                    "📅 **Quarterly Review**: Schedule detailed compliance assessment within 30 days",
                    "📚 **Process Improvement**: Review and optimize tax planning procedures",
                    "🎯 **Focused Training**: Provide targeted training on identified risk areas",
                    "📈 **Trend Monitoring**: Establish regular monitoring of key risk indicators"
                ])
            else:
                recommendations.extend([
                    "✅ **Maintain Standards**: Continue current compliance practices",
                    "🔄 **Regular Reviews**: Schedule annual comprehensive compliance assessment",
                    "📊 **Best Practices**: Consider sharing compliance strategies with other clients",
                    "🎯 **Proactive Planning**: Focus on tax optimization opportunities"
                ])
            
            for recommendation in recommendations:
                st.markdown(recommendation)
            
            # Compliance Action Plan
            st.subheader("📋 30-Day Action Plan")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Week 1-2:**")
                st.markdown("- [ ] Complete documentation review")
                st.markdown("- [ ] Analyze deduction justifications")
                st.markdown("- [ ] Schedule stakeholder meetings")
                
                st.markdown("**Week 3-4:**")
                st.markdown("- [ ] Implement corrective measures")
                st.markdown("- [ ] Update internal processes")
                st.markdown("- [ ] Prepare compliance report")
            
            with col2:
                st.markdown("**Priority Actions:**")
                if latest_client['DeductionRatio'] > 0.3:
                    st.markdown("🔴 Review high deduction claims")
                if latest_client['Filing_Delay_Days'] > 30:
                    st.markdown("🔴 Streamline filing processes")
                if latest_client['Compliance_Score'] < 70:
                    st.markdown("🔴 Address compliance gaps")
                
                st.markdown("📞 **Next Review Date:**")
                next_review = datetime.now() + timedelta(days=30)
                st.markdown(f"{next_review.strftime('%B %d, %Y')}")
            
            # Download Report
            st.markdown("---")
            
            # Create downloadable report
            report_text = f"""
TAX RISK ASSESSMENT REPORT
Client: {client_name}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

EXECUTIVE SUMMARY:
{client_name} {summary_text} with an audit probability of {latest_client['Audit_Probability']:.1%}.

KEY METRICS:
- Risk Level: {latest_client['Risk_Level']}
- Compliance Score: {latest_client['Compliance_Score']:.1f}%
- Deduction Ratio: {latest_client['DeductionRatio']:.1%}
- Total Risk Flags: {latest_client['TotalRiskFlags']}

RECOMMENDATIONS:
{chr(10).join(['- ' + rec.replace('**', '').replace('🚨', '').replace('📋', '').replace('⚖️', '').replace('📊', '').strip() for rec in recommendations])}

This report was generated by the AI Tax Risk Management System.
            """
            
            st.download_button(
                label="📥 Download Full Report",
                data=report_text,
                file_name=f"{client_name}_risk_report_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain",
                use_container_width=True
            )
    
    def render_portfolio_overview(self):
        """Render portfolio overview page"""
        st.markdown('<h1 class="main-header">Portfolio Risk Overview</h1>', 
                   unsafe_allow_html=True)
        
        # Portfolio Metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            total_clients = len(self.latest_data)
            st.metric("Total Clients", f"{total_clients:,}")
        
        with col2:
            high_risk = len(self.latest_data[self.latest_data['Risk_Level'] == 'High'])
            st.metric("High Risk", high_risk, delta=f"{high_risk/total_clients:.1%}")
        
        with col3:
            portfolio_value = self.latest_data['Turnover'].sum()
            st.metric("Portfolio Value", f"₹{portfolio_value/10000000:.0f}Cr")
        
        with col4:
            avg_compliance = self.latest_data['Compliance_Score'].mean()
            st.metric("Avg Compliance", f"{avg_compliance:.1f}%")
        
        with col5:
            at_risk_value = self.latest_data[
                self.latest_data['Risk_Level'] == 'High'
            ]['Turnover'].sum()
            st.metric("Value at Risk", f"₹{at_risk_value/10000000:.0f}Cr")
        
        st.markdown("---")
        
        # Portfolio Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Risk Distribution by Industry")
            industry_risk = pd.crosstab(
                self.latest_data['Industry'], 
                self.latest_data['Risk_Level']
            )
            
            fig = px.bar(
                industry_risk,
                title="Risk Levels Across Industries",
                color_discrete_map={
                    'Low': '#48dbfb',
                    'Medium': '#feca57', 
                    'High': '#ff6b6b'
                }
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Compliance Score Distribution")
            fig = px.histogram(
                self.latest_data,
                x='Compliance_Score',
                nbins=20,
                title="Client Compliance Score Distribution",
                color_discrete_sequence=['#667eea']
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # Client Risk Table
        st.subheader("Client Risk Summary")
        
        # Risk priority table
        display_cols = [
            'ClientName', 'Industry', 'Risk_Level', 'Audit_Probability',
            'Compliance_Score', 'DeductionRatio', 'TotalRiskFlags'
        ]
        
        risk_summary = self.latest_data[display_cols].copy()
        risk_summary['Audit_Probability'] = risk_summary['Audit_Probability'].apply(lambda x: f"{x:.1%}")
        risk_summary['DeductionRatio'] = risk_summary['DeductionRatio'].apply(lambda x: f"{x:.1%}")
        risk_summary['Compliance_Score'] = risk_summary['Compliance_Score'].apply(lambda x: f"{x:.1f}%")
        
        # Sort by risk level and audit probability
        risk_order = {'High': 3, 'Medium': 2, 'Low': 1}
        risk_summary['Risk_Sort'] = risk_summary['Risk_Level'].map(risk_order)
        risk_summary = risk_summary.sort_values(['Risk_Sort', 'ClientName'], ascending=[False, True])
        risk_summary = risk_summary.drop('Risk_Sort', axis=1)
        
        # Style the dataframe
        def highlight_risk(row):
            if row['Risk_Level'] == 'High':
                return ['background-color: #ffebee'] * len(row)
            elif row['Risk_Level'] == 'Medium':
                return ['background-color: #fff9c4'] * len(row)
            else:
                return ['background-color: #e8f5e8'] * len(row)
        
        styled_df = risk_summary.style.apply(highlight_risk, axis=1)
        st.dataframe(styled_df, use_container_width=True, height=400)


def main():
    """Main function to run the Streamlit app"""
    
    # Initialize the app
    app = TaxRiskStreamlitApp()
    
    # Render sidebar and get current page
    current_page = app.render_sidebar()
    
    # Render the appropriate page
    if current_page == "Dashboard":
        app.render_dashboard()
    elif current_page == "Client Analysis":
        app.render_client_analysis()
    elif current_page == "Risk Reports":
        app.render_risk_reports()
    elif current_page == "Portfolio Overview":
        app.render_portfolio_overview()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🏛️ <strong>Tax Risk Management System v2.0</strong></p>
        <p>AI-Powered Tax Compliance & Risk Assessment</p>
        <p><em>Built with Streamlit, Plotly, and Advanced Machine Learning</em></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()