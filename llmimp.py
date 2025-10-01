import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
import os
from typing import Dict, List, Optional, Union
import time
import logging
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TaxAdvisoryConfig:
    """Configuration for tax advisory engine"""
    max_retries: int = 3
    retry_delay: float = 2.0
    max_tokens: int = 1500
    temperature: float = 0.7
    fallback_mode: bool = True
    timeout_seconds: int = 30

class EnhancedTaxAdvisoryEngine:
    """
    Enhanced Tax Advisory Engine with improved error handling and fallback mechanisms
    Supports multiple LLM providers and graceful degradation
    """
    
    def __init__(self, api_key: Optional[str] = None, provider: str = "openai", config: Optional[TaxAdvisoryConfig] = None):
        """Initialize the enhanced advisory engine"""
        
        self.config = config or TaxAdvisoryConfig()
        self.provider = provider.lower()
        self.client = None
        self.model = None
        
        # Initialize LLM client based on provider
        self._initialize_llm_client(api_key)
        
        # Enhanced prompt templates
        self.prompt_templates = self._create_enhanced_prompt_templates()
        
        # Tax domain knowledge base
        self.tax_knowledge = self._initialize_tax_knowledge()
        
        # Report cache to avoid redundant API calls
        self.report_cache = {}
        
    def _initialize_llm_client(self, api_key: Optional[str] = None):
        """Initialize LLM client with proper error handling"""
        
        if self.provider == "openai":
            try:
                from openai import OpenAI
                
                # Get API key
                if api_key:
                    self.client = OpenAI(api_key=api_key)
                else:
                    api_key = os.getenv('OPENAI_API_KEY')
                    if api_key:
                        self.client = OpenAI(api_key=api_key)
                    else:
                        logger.warning("No OpenAI API key provided")
                        return
                
                # Test and select best available model
                self._select_best_model()
                
            except ImportError:
                logger.error("OpenAI library not installed. Run: pip install openai")
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}")
        
        elif self.provider == "anthropic":
            try:
                import anthropic
                api_key = api_key or os.getenv('ANTHROPIC_API_KEY')
                if api_key:
                    self.client = anthropic.Anthropic(api_key=api_key)
                    self.model = "claude-3-sonnet-20240229"
                    logger.info("Anthropic Claude initialized successfully")
                else:
                    logger.warning("No Anthropic API key provided")
            except ImportError:
                logger.error("Anthropic library not installed. Run: pip install anthropic")
            except Exception as e:
                logger.error(f"Failed to initialize Anthropic client: {e}")
        
        else:
            logger.error(f"Unsupported provider: {self.provider}")
    
    def _select_best_model(self):
        """Select the best available OpenAI model"""
        model_priority = ['gpt-4-turbo', 'gpt-4', 'gpt-3.5-turbo']
        
        for model_name in model_priority:
            try:
                # Test with a minimal request
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": "Test"}],
                    max_tokens=5,
                    timeout=10
                )
                
                if response.choices[0].message.content:
                    self.model = model_name
                    logger.info(f"Selected OpenAI model: {model_name}")
                    return
                    
            except Exception as e:
                logger.debug(f"Model {model_name} not available: {e}")
                continue
        
        logger.error("No OpenAI models are available")
    
    def _initialize_tax_knowledge(self) -> Dict:
        """Initialize comprehensive tax domain knowledge"""
        return {
            'indian_tax_limits': {
                'audit_threshold': 100000000,  # 10 crores
                'tds_threshold': 40000,
                'gst_threshold': 2000000,
                'cash_limit': 200000
            },
            
            'risk_indicators': {
                'high_deduction_ratio': 0.30,
                'extreme_deduction_ratio': 0.45,
                'high_cash_ratio': 0.20,
                'filing_delay_days': 30,
                'penalty_threshold': 50000
            },
            
            'industry_patterns': {
                'IT': {'typical_deduction': 0.15, 'cash_usage': 0.05, 'audit_risk': 0.08},
                'Manufacturing': {'typical_deduction': 0.35, 'cash_usage': 0.15, 'audit_risk': 0.12},
                'Retail': {'typical_deduction': 0.25, 'cash_usage': 0.25, 'audit_risk': 0.15},
                'Construction': {'typical_deduction': 0.40, 'cash_usage': 0.35, 'audit_risk': 0.25}
            },
            
            'compliance_actions': {
                'immediate': ['File pending returns', 'Pay outstanding taxes', 'Reconcile TDS'],
                'short_term': ['Implement digital payment systems', 'Improve documentation', 'Regular compliance review'],
                'long_term': ['Strategic tax planning', 'System automation', 'Professional consultation']
            }
        }
    
    def _create_enhanced_prompt_templates(self) -> Dict[str, str]:
        """Create comprehensive prompt templates with tax domain expertise"""
        
        return {
            'risk_assessment': """
            As an expert Indian tax consultant, analyze this client's tax risk profile and provide a comprehensive assessment.

            CLIENT PROFILE:
            - Name: {client_name}
            - Industry: {industry} 
            - Annual Turnover: ₹{turnover:,.0f}
            - Entity Type: {entity_type}
            
            KEY METRICS:
            - Deduction Ratio: {deduction_ratio:.1%} (Industry avg: ~{industry_avg:.1%})
            - Cash Transaction Ratio: {cash_ratio:.1%}
            - Filing Delay: {filing_delay:.0f} days average
            - Compliance Score: {compliance_score:.1f}/100
            - Growth Rate: {growth_rate:+.1f}%
            - Total Risk Flags: {risk_flags}

            ANALYSIS REQUIREMENTS:
            1. Assess current compliance status against Indian tax regulations
            2. Identify top 3 critical risk areas
            3. Evaluate audit probability and potential penalties
            4. Consider industry-specific compliance patterns
            
            Provide a structured analysis focusing on actionable insights for Indian tax compliance.
            """,
            
            'recommendations': """
            As a senior tax advisor specializing in Indian taxation, provide specific recommendations for this client.
            
            CLIENT SITUATION:
            {client_context}
            
            IDENTIFIED RISKS:
            {key_risks}
            
            REQUIREMENTS:
            Generate exactly 3 prioritized recommendations that are:
            1. Specific to Indian tax law and regulations
            2. Actionable with clear timelines
            3. Risk-mitigation focused
            4. Cost-effective for the business size
            
            Format each recommendation as:
            **Priority X: [Action Title]**
            - Specific steps to implement
            - Timeline: [X months/weeks]
            - Expected impact: [Quantified benefit]
            - Indian tax provisions involved
            
            Focus on practical solutions that address the highest-risk areas first.
            """,
            
            'compliance_roadmap': """
            Create a detailed 12-month tax compliance roadmap for this client.
            
            CLIENT DETAILS:
            - Industry: {industry}
            - Risk Level: {risk_level}
            - Main Issues: {main_issues}
            - Business Size: {turnover} turnover
            
            ROADMAP REQUIREMENTS:
            1. Immediate actions (0-3 months) - Critical compliance issues
            2. Short-term goals (3-6 months) - Process improvements  
            3. Medium-term objectives (6-12 months) - Strategic planning
            4. Include specific Indian tax calendar dates and deadlines
            5. Mention relevant forms, returns, and documentation
            
            Structure as month-by-month action plan with Indian tax compliance focus.
            """,
            
            'penalty_analysis': """
            Analyze the potential penalty exposure for this client under Indian tax laws.
            
            CLIENT RISK PROFILE:
            - Current penalties: ₹{penalty_amount:,.0f}
            - Risk factors: {risk_summary}
            - Business turnover: ₹{turnover:,.0f}
            - Compliance history: {compliance_history}
            
            ANALYSIS SCOPE:
            1. Current penalty exposure under Income Tax Act
            2. Potential GST penalties and interest
            3. TDS default implications
            4. Risk of prosecution under Indian tax laws
            5. Estimated financial impact range
            
            Provide specific penalty calculations and mitigation strategies under Indian taxation.
            """
        }
    
    def safe_llm_call(self, prompt: str, context: str = "") -> str:
        """Enhanced LLM call with comprehensive error handling"""
        
        # Check cache first
        cache_key = hash(prompt + context)
        if cache_key in self.report_cache:
            logger.info("Using cached response")
            return self.report_cache[cache_key]
        
        if not self.client or not self.model:
            logger.warning("LLM not available, using fallback generation")
            return self._generate_fallback_content(prompt, context)
        
        for attempt in range(self.config.max_retries):
            try:
                logger.info(f"LLM API call attempt {attempt + 1}")
                
                if self.provider == "openai":
                    response = self._call_openai(prompt, context)
                elif self.provider == "anthropic":
                    response = self._call_anthropic(prompt, context)
                else:
                    raise ValueError(f"Unsupported provider: {self.provider}")
                
                if response and response.strip():
                    # Cache successful response
                    self.report_cache[cache_key] = response
                    logger.info("LLM call successful")
                    return response
                else:
                    raise ValueError("Empty response from LLM")
                    
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
                else:
                    logger.error(f"All {self.config.max_retries} attempts failed")
                    if self.config.fallback_mode:
                        return self._generate_fallback_content(prompt, context)
                    else:
                        return f"❌ Error: Could not generate content after {self.config.max_retries} attempts"
        
        return "❌ Unexpected error in LLM processing"
    
    def _call_openai(self, prompt: str, context: str = "") -> str:
        """Call OpenAI API with proper error handling"""
        
        system_message = """You are an expert Indian tax consultant with deep knowledge of:
        - Income Tax Act, 1961
        - GST laws and regulations  
        - TDS provisions and compliance
        - Corporate tax planning strategies
        - Penalty and prosecution provisions
        
        Provide practical, actionable advice specific to Indian taxation."""
        
        if context:
            prompt = f"Context: {context}\n\nQuery: {prompt}"
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            timeout=self.config.timeout_seconds
        )
        
        return response.choices[0].message.content.strip()
    
    def _call_anthropic(self, prompt: str, context: str = "") -> str:
        """Call Anthropic Claude API"""
        
        system_prompt = """You are an expert Indian tax consultant with comprehensive knowledge of Indian tax laws, 
        regulations, and compliance requirements. Provide practical, specific advice."""
        
        if context:
            prompt = f"Context: {context}\n\nQuery: {prompt}"
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system_prompt,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        return response.content[0].text.strip()
    
    def _generate_fallback_content(self, prompt: str, context: str = "") -> str:
        """Generate structured fallback content using tax domain knowledge"""
        
        if "risk_assessment" in prompt.lower():
            return self._generate_risk_assessment_fallback(context)
        elif "recommendations" in prompt.lower():
            return self._generate_recommendations_fallback(context)
        elif "roadmap" in prompt.lower() or "timeline" in prompt.lower():
            return self._generate_roadmap_fallback(context)
        elif "penalty" in prompt.lower():
            return self._generate_penalty_analysis_fallback(context)
        else:
            return self._generate_generic_fallback(context)
    
    def _generate_risk_assessment_fallback(self, context: str) -> str:
        """Generate fallback risk assessment"""
        return f"""
# TAX RISK ASSESSMENT

## Current Compliance Status
Based on the provided data, the client shows several areas of concern that require immediate attention.

## Key Risk Areas Identified

1. **Deduction Compliance Risk**
   - Current deduction patterns may require documentation review
   - Industry benchmark comparison needed for validation

2. **Filing and Payment Compliance**  
   - Monitor filing deadlines to avoid penalties
   - Ensure timely tax payments and TDS deposits

3. **Documentation and Record Keeping**
   - Strengthen documentation processes
   - Implement regular compliance reviews

## Recommended Actions
- Immediate compliance review
- Professional consultation recommended
- Implementation of systematic monitoring

*Note: This is a system-generated assessment. Professional tax consultation is recommended for comprehensive analysis.*
        """.strip()
    
    def _generate_recommendations_fallback(self, context: str) -> str:
        """Generate fallback recommendations"""
        return f"""
# TAX COMPLIANCE RECOMMENDATIONS

## Priority 1: Immediate Compliance Review
**Action:** Conduct comprehensive compliance audit
- Timeline: 2-4 weeks
- Expected impact: Risk mitigation and penalty avoidance
- Focus: Filing status, pending returns, TDS compliance

## Priority 2: Documentation Enhancement
**Action:** Implement robust documentation system
- Timeline: 1-2 months  
- Expected impact: Better audit preparedness
- Focus: Transaction records, supporting documents, digital filing

## Priority 3: Strategic Tax Planning
**Action:** Develop annual tax planning strategy
- Timeline: 3-6 months
- Expected impact: Optimized tax efficiency
- Focus: Legitimate deduction optimization, compliance automation

*Professional consultation recommended for implementation guidance.*
        """.strip()
    
    def _generate_roadmap_fallback(self, context: str) -> str:
        """Generate fallback compliance roadmap"""
        return f"""
# 12-MONTH TAX COMPLIANCE ROADMAP

## Quarter 1 (0-3 months): Foundation
- Complete pending tax filings
- Reconcile TDS payments and filings  
- Implement basic compliance calendar
- Review and update business registrations

## Quarter 2 (3-6 months): Process Improvement
- Digitize record keeping systems
- Establish monthly compliance reviews
- Train finance team on tax updates
- Implement automated reminder systems

## Quarter 3 (6-9 months): Optimization
- Strategic tax planning for next financial year
- Review deduction strategies and documentation
- Assess advance tax payment requirements
- Professional consultation for complex matters

## Quarter 4 (9-12 months): Strategic Planning
- Annual compliance review and assessment
- Plan for upcoming regulatory changes
- Evaluate tax-efficient business structures
- Prepare comprehensive tax strategy for next year

*Timeline may vary based on specific client circumstances and regulatory changes.*
        """.strip()
    
    def _generate_penalty_analysis_fallback(self, context: str) -> str:
        """Generate fallback penalty analysis"""
        return f"""
# PENALTY EXPOSURE ANALYSIS

## Current Penalty Status
Review of current penalty exposure and potential risks under Indian tax laws.

## Key Risk Areas

### Income Tax Penalties
- Late filing penalties under Section 234F
- Interest on delayed tax payments under Section 234A, 234B, 234C
- Penalty for underreporting income under Section 270A

### GST Penalties  
- Late filing penalties for GST returns
- Interest on delayed GST payments
- Penalty for non-compliance with GST provisions

### TDS Compliance
- Penalty for late TDS deposits under Section 221
- Interest on delayed TDS payments
- Consequences of non-filing of TDS returns

## Mitigation Strategy
1. Immediate rectification of compliance gaps
2. Voluntary disclosure where applicable
3. Professional representation for penalty matters
4. Implementation of preventive compliance measures

*Specific penalty calculations require detailed case analysis by qualified professionals.*
        """.strip()
    
    def _generate_generic_fallback(self, context: str) -> str:
        """Generate generic fallback content"""
        return f"""
# TAX ADVISORY ANALYSIS

## Analysis Overview
A comprehensive review of the tax compliance situation has been conducted based on available data.

## Key Observations
- Multiple compliance areas require attention
- Systematic approach recommended for risk mitigation
- Professional consultation advised for complex matters

## Recommended Next Steps
1. Detailed compliance audit
2. Risk assessment and prioritization  
3. Implementation of corrective measures
4. Ongoing monitoring and review

## Important Note
This analysis is based on system-generated insights. For specific legal advice and detailed compliance guidance, consultation with qualified tax professionals is strongly recommended.

The Indian tax landscape is complex and subject to frequent changes. Regular professional guidance ensures compliance with current regulations and optimal tax planning strategies.
        """.strip()
    
    def prepare_client_data_for_analysis(self, client_row: Union[pd.Series, Dict]) -> Dict:
        """Prepare client data with comprehensive context"""
        
        if isinstance(client_row, pd.Series):
            data = client_row.to_dict()
        else:
            data = client_row.copy()
        
        # Extract and validate key metrics
        client_data = {
            'client_name': data.get('ClientName', f"Client {data.get('ClientID', 'Unknown')}"),
            'industry': data.get('Industry', 'Unknown'),
            'entity_type': data.get('EntityType', 'Unknown'),
            'turnover': float(data.get('Avg_Annual_Turnover', data.get('Turnover', 0))),
            'deduction_ratio': float(data.get('Current_Deduction_Ratio', data.get('DeductionRatio', 0))),
            'cash_ratio': float(data.get('CashTransactionRatio', 0)),
            'growth_rate': float(data.get('Income_Growth_Rate_%', 0)),
            'risk_level': data.get('Risk_Level', 'Unknown'),
            'risk_score': float(data.get('Overall_Risk_Score', 0)),
            'filing_delay': float(data.get('Avg_Filing_Delay_Days', data.get('Filing_Delay_Days', 0))),
            'penalty_amount': float(data.get('Penalty_Amount', 0)),
            'compliance_score': float(data.get('Compliance_Score', 0)),
            'risk_flags': int(data.get('Total_Risk_Flags', data.get('TotalRiskFlags', 0)))
        }
        
        # Add industry benchmarks
        industry = client_data['industry']
        if industry in self.tax_knowledge['industry_patterns']:
            client_data['industry_avg'] = self.tax_knowledge['industry_patterns'][industry]['typical_deduction']
        else:
            client_data['industry_avg'] = 0.25  # Default average
        
        return client_data
    
    def generate_comprehensive_tax_advisory(self, client_data: Dict, include_penalty_analysis: bool = True) -> Dict[str, str]:
        """Generate comprehensive tax advisory report"""
        
        logger.info(f"Generating advisory for {client_data.get('client_name', 'Unknown Client')}")
        
        report_components = {}
        
        try:
            # 1. Risk Assessment
            logger.info("Generating risk assessment...")
            risk_prompt = self.prompt_templates['risk_assessment'].format(**client_data)
            risk_assessment = self.safe_llm_call(risk_prompt)
            report_components['risk_assessment'] = risk_assessment
            
            # 2. Strategic Recommendations
            logger.info("Generating recommendations...")
            client_context = self._build_client_context(client_data)
            rec_prompt = self.prompt_templates['recommendations'].format(
                client_context=client_context,
                key_risks=risk_assessment[:500]  # Truncate for context
            )
            recommendations = self.safe_llm_call(rec_prompt)
            report_components['recommendations'] = recommendations
            
            # 3. Compliance Roadmap
            logger.info("Creating compliance roadmap...")
            roadmap_prompt = self.prompt_templates['compliance_roadmap'].format(
                industry=client_data['industry'],
                risk_level=client_data['risk_level'],
                main_issues=f"Deduction ratio: {client_data['deduction_ratio']:.1%}, Filing delays: {client_data['filing_delay']:.0f} days",
                turnover=f"₹{client_data['turnover']:,.0f}"
            )
            roadmap = self.safe_llm_call(roadmap_prompt)
            report_components['compliance_roadmap'] = roadmap
            
            # 4. Penalty Analysis (if requested)
            if include_penalty_analysis and client_data.get('penalty_amount', 0) > 0:
                logger.info("Generating penalty analysis...")
                penalty_prompt = self.prompt_templates['penalty_analysis'].format(
                    penalty_amount=client_data['penalty_amount'],
                    risk_summary=f"{client_data['risk_flags']} risk flags identified",
                    turnover=client_data['turnover'],
                    compliance_history=f"Compliance score: {client_data['compliance_score']:.1f}/100"
                )
                penalty_analysis = self.safe_llm_call(penalty_prompt)
                report_components['penalty_analysis'] = penalty_analysis
            
            # 5. Generate final comprehensive report
            logger.info("Formatting comprehensive report...")
            final_report = self._format_final_report(client_data, report_components)
            report_components['comprehensive_report'] = final_report
            
            logger.info("Tax advisory generation completed successfully")
            return report_components
            
        except Exception as e:
            logger.error(f"Error in advisory generation: {e}")
            return self._generate_emergency_fallback(client_data)
    
    def _build_client_context(self, client_data: Dict) -> str:
        """Build comprehensive client context string"""
        context = f"""
        Client: {client_data['client_name']}
        Industry: {client_data['industry']} 
        Entity Type: {client_data['entity_type']}
        Annual Turnover: ₹{client_data['turnover']:,.0f}
        
        Risk Profile:
        - Overall Risk Level: {client_data['risk_level']}
        - Risk Score: {client_data['risk_score']:.1f}/100
        - Active Risk Flags: {client_data['risk_flags']}
        
        Key Metrics:
        - Deduction Ratio: {client_data['deduction_ratio']:.1%}
        - Cash Transaction Ratio: {client_data['cash_ratio']:.1%}
        - Average Filing Delay: {client_data['filing_delay']:.0f} days
        - Compliance Score: {client_data['compliance_score']:.1f}/100
        - Business Growth Rate: {client_data['growth_rate']:+.1f}%
        
        Financial Impact:
        - Historical Penalties: ₹{client_data['penalty_amount']:,.0f}
        """
        return context.strip()
    
    def _format_final_report(self, client_data: Dict, components: Dict[str, str]) -> str:
        """Format the final comprehensive report"""
        
        report_date = datetime.now().strftime("%B %d, %Y")
        
        report = f"""
# COMPREHENSIVE TAX ADVISORY REPORT

**Client:** {client_data['client_name']}  
**Industry:** {client_data['industry']}  
**Report Date:** {report_date}  
**Risk Level:** {client_data['risk_level']} (Score: {client_data['risk_score']:.1f}/100)

---

## EXECUTIVE SUMMARY

**Business Overview:**
- Annual Turnover: ₹{client_data['turnover']:,.0f}
- Entity Type: {client_data['entity_type']}
- Growth Rate: {client_data['growth_rate']:+.1f}% annually

**Key Risk Indicators:**
- Deduction Ratio: {client_data['deduction_ratio']:.1%} (Industry avg: ~{client_data.get('industry_avg', 0.25):.1%})
- Filing Compliance: {client_data['filing_delay']:.0f} days average delay
- Current Compliance Score: {client_data['compliance_score']:.1f}/100

---

## DETAILED RISK ASSESSMENT

{components.get('risk_assessment', 'Risk assessment not available')}

---

## STRATEGIC RECOMMENDATIONS

{components.get('recommendations', 'Recommendations not available')}

---

## 12-MONTH COMPLIANCE ROADMAP

{components.get('compliance_roadmap', 'Compliance roadmap not available')}

"""
        
        # Add penalty analysis if available
        if 'penalty_analysis' in components:
            report += f"""
---

## PENALTY EXPOSURE ANALYSIS

{components['penalty_analysis']}

"""
        
        report += f"""
---

## IMPORTANT DISCLAIMERS

1. **Professional Consultation Required:** This analysis is based on provided data and general tax principles. Specific legal and tax advice should be obtained from qualified professionals.

2. **Regulatory Changes:** Indian tax laws are subject to frequent amendments. Current compliance requirements may differ from those at the time of this report.

3. **Data Accuracy:** The accuracy of this analysis depends on the completeness and correctness of the input data provided.

4. **Implementation Guidance:** All recommendations should be implemented under professional supervision with consideration of the client's specific circumstances.

---

*Report generated by Enhanced Tax Advisory Engine*  
*Generated on {report_date}*  
*For professional consultation and implementation guidance, engage qualified tax advisors*
        """
        
        return report.strip()
    
    def _generate_emergency_fallback(self, client_data: Dict) -> Dict[str, str]:
        """Generate emergency fallback report when all else fails"""
        
        fallback_report = f"""
# TAX ADVISORY REPORT - SYSTEM GENERATED

**Client:** {client_data.get('client_name', 'Unknown')}
**Date:** {datetime.now().strftime("%B %d, %Y")}

## COMPLIANCE ANALYSIS
Based on the available data, this client requires attention in the following areas:

### Current Status
- Turnover: ₹{client_data.get('turnover', 0):,.0f}
- Risk Level: {client_data.get('risk_level', 'Unknown')}
- Compliance Score: {client_data.get('compliance_score', 0):.1f}/100

### Key Recommendations
1. **Immediate Review Required**
   - Conduct comprehensive compliance audit
   - Review all pending filings and payments
   
2. **Process Improvement**
   - Implement systematic compliance monitoring
   - Enhance documentation procedures
   
3. **Professional Consultation**
   - Engage qualified tax professionals
   - Develop strategic tax planning approach

## IMPORTANT
This is a system-generated report. Professional tax consultation is strongly recommended for specific guidance and implementation.
        """
        
        return {
            'risk_assessment': 'System-generated risk assessment - professional review recommended',
            'recommendations': 'Standard compliance recommendations - customization required',
            'compliance_roadmap': 'Generic compliance roadmap - professional planning needed',
            'comprehensive_report': fallback_report.strip()
        }
    
    def batch_generate_advisories(self, client_data_list: List[Dict], 
                                 batch_size: int = 5, delay_between_batches: float = 10.0) -> Dict[str, Dict]:
        """Generate advisories for multiple clients with rate limiting"""
        
        logger.info(f"Starting batch generation for {len(client_data_list)} clients")
        
        results = {}
        failed_clients = []
        
        # Process in batches to respect API rate limits
        for i in range(0, len(client_data_list), batch_size):
            batch = client_data_list[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}: clients {i+1}-{min(i+batch_size, len(client_data_list))}")
            
            for client_data in batch:
                client_id = client_data.get('client_name', f"Client_{i}")
                
                try:
                    advisory = self.generate_comprehensive_tax_advisory(client_data)
                    results[client_id] = advisory
                    logger.info(f"✅ Generated advisory for {client_id}")
                    
                    # Short delay between individual requests
                    time.sleep(1.0)
                    
                except Exception as e:
                    logger.error(f"❌ Failed to generate advisory for {client_id}: {e}")
                    failed_clients.append(client_id)
                    continue
            
            # Longer delay between batches
            if i + batch_size < len(client_data_list):
                logger.info(f"Batch completed. Waiting {delay_between_batches} seconds before next batch...")
                time.sleep(delay_between_batches)
        
        logger.info(f"Batch generation completed. Success: {len(results)}, Failed: {len(failed_clients)}")
        
        if failed_clients:
            logger.warning(f"Failed clients: {', '.join(failed_clients)}")
        
        return results
    
    def save_advisory_report(self, advisory_data: Dict[str, str], client_id: str, output_dir: str = ".") -> str:
        """Save advisory report to file"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create safe filename
        safe_client_id = "".join(c for c in str(client_id) if c.isalnum() or c in (' ', '-', '_')).rstrip()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"tax_advisory_{safe_client_id}_{timestamp}.txt"
        filepath = os.path.join(output_dir, filename)
        
        # Save comprehensive report
        with open(filepath, 'w', encoding='utf-8') as f:
            if 'comprehensive_report' in advisory_data:
                f.write(advisory_data['comprehensive_report'])
            else:
                f.write("# TAX ADVISORY REPORT\n\n")
                f.write(f"Client: {client_id}\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                for section, content in advisory_data.items():
                    f.write(f"## {section.upper().replace('_', ' ')}\n\n")
                    f.write(content)
                    f.write("\n\n")
        
        logger.info(f"Advisory report saved: {filepath}")
        return filepath


def load_enhanced_client_data(risk_file: str, trend_file: str = None) -> pd.DataFrame:
    """Load and merge enhanced client data from multiple sources"""
    
    try:
        # Load primary risk data
        risk_df = pd.read_csv(risk_file)
        logger.info(f"Loaded risk data: {len(risk_df)} records")
        
        # Load trend data if available
        if trend_file and os.path.exists(trend_file):
            trend_df = pd.read_csv(trend_file)
            logger.info(f"Loaded trend data: {len(trend_df)} records")
            
            # Merge datasets
            merged_df = risk_df.merge(
                trend_df[['ClientID', 'Income_Growth_Rate_%', 'Current_Deduction_Ratio', 
                         'Avg_Filing_Delay_Days', 'Avg_Annual_Turnover', 'Compliance_Trajectory_Score']],
                on='ClientID', how='left'
            )
        else:
            logger.warning("Trend file not found, using risk data only")
            merged_df = risk_df
        
        return merged_df
        
    except Exception as e:
        logger.error(f"Error loading client data: {e}")
        return pd.DataFrame()


def create_sample_data_for_testing() -> List[Dict]:
    """Create sample data for testing when real data is not available"""
    
    sample_clients = [
        {
            'client_name': 'Tech Innovations Pvt Ltd',
            'industry': 'IT',
            'entity_type': 'Private Limited',
            'turnover': 45000000,
            'deduction_ratio': 0.32,
            'cash_ratio': 0.08,
            'growth_rate': 18.5,
            'risk_level': 'Medium',
            'risk_score': 65.2,
            'filing_delay': 25,
            'penalty_amount': 125000,
            'compliance_score': 72.8,
            'risk_flags': 4
        },
        {
            'client_name': 'Manufacturing Solutions Ltd',
            'industry': 'Manufacturing',
            'entity_type': 'Private Limited',
            'turnover': 120000000,
            'deduction_ratio': 0.28,
            'cash_ratio': 0.18,
            'growth_rate': 8.2,
            'risk_level': 'High',
            'risk_score': 78.9,
            'filing_delay': 45,
            'penalty_amount': 350000,
            'compliance_score': 58.4,
            'risk_flags': 6
        },
        {
            'client_name': 'Green Energy Corp',
            'industry': 'Energy',
            'entity_type': 'Private Limited',
            'turnover': 85000000,
            'deduction_ratio': 0.22,
            'cash_ratio': 0.12,
            'growth_rate': 25.8,
            'risk_level': 'Low',
            'risk_score': 35.1,
            'filing_delay': 8,
            'penalty_amount': 0,
            'compliance_score': 89.2,
            'risk_flags': 2
        }
    ]
    
    return sample_clients

# Fix for the main() function - replace lines around line 1035

def main():
    """Enhanced main execution function"""
    
    print("🚀 ENHANCED TAX ADVISORY ENGINE")
    print("="*60)
    print("Features:")
    print("- Multi-provider LLM support (OpenAI, Anthropic)")
    print("- Comprehensive error handling and fallbacks")
    print("- Batch processing with rate limiting")
    print("- Professional tax domain expertise")
    print("- Structured report generation")
    print("="*60)
    
    # Configuration
    config = TaxAdvisoryConfig(
        max_retries=3,
        retry_delay=2.0,
        fallback_mode=True,
        timeout_seconds=30
    )
    
    # Get user preferences
    print("\nChoose LLM Provider:")
    print("1. OpenAI (GPT-4/GPT-3.5)")
    print("2. Anthropic (Claude)")
    print("3. Use fallback mode (no LLM)")
    
    provider_choice = input("Enter choice (1-3): ").strip()
    
    if provider_choice == "1":
        provider = "openai"
        api_key = input("Enter OpenAI API key (or press Enter if set as env variable): ").strip() or None
    elif provider_choice == "2":
        provider = "anthropic"
        api_key = input("Enter Anthropic API key (or press Enter if set as env variable): ").strip() or None
    else:
        provider = "fallback"
        api_key = None
        config.fallback_mode = True
        print("Using fallback mode - no LLM API required")
    
    # Initialize advisory engine
    try:
        if provider == "fallback":
            advisory_engine = EnhancedTaxAdvisoryEngine(api_key=None, provider="openai", config=config)
            advisory_engine.client = None  # Force fallback mode
        else:
            advisory_engine = EnhancedTaxAdvisoryEngine(api_key=api_key, provider=provider, config=config)
        
        print(f"✅ Advisory engine initialized with {provider} provider")
        
    except Exception as e:
        logger.error(f"Failed to initialize advisory engine: {e}")
        return
    
    # Load client data
    print("\n📂 Loading client data...")
    
    risk_file = "enhanced_tax_analysis_intelligent_risk_flags.csv"
    trend_file = "enhanced_tax_analysis_comprehensive_trends.csv"
    
    client_df = load_enhanced_client_data(risk_file, trend_file)
    
    if len(client_df) == 0:
        print("⚠️ No data loaded. Using sample data for demonstration...")
        sample_data = create_sample_data_for_testing()
        
        print(f"\n📋 Sample clients available:")
        for i, client in enumerate(sample_data, 1):
            print(f"{i}. {client['client_name']} - {client['industry']} - Risk: {client['risk_level']}")
        
        # Generate reports for sample data
        print("\n🔄 Generating sample reports...")
        results = {}
        
        for client in sample_data:
            client_data = advisory_engine.prepare_client_data_for_analysis(client)
            advisory = advisory_engine.generate_comprehensive_tax_advisory(client_data)
            
            # Save report
            filename = advisory_engine.save_advisory_report(
                advisory, client['client_name'], "sample_reports"
            )
            results[client['client_name']] = filename
        
        print(f"\n✅ Generated {len(results)} sample reports")
        for client_name, filename in results.items():
            print(f"  📄 {client_name}: {filename}")
            
    else:
        print(f"✅ Loaded data for {len(client_df)} clients")
        
        # Show analysis options
        print("\n📊 Analysis Options:")
        print("1. Generate report for specific client")
        print("2. Generate reports for high-risk clients (top 5)")
        print("3. Batch generate for all critical/high risk clients")
        print("4. Custom selection")
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        selected_clients_df = pd.DataFrame()  # Initialize as empty DataFrame
        
        if choice == "1":
            # Single client
            unique_clients = client_df.drop_duplicates('ClientID')[['ClientID', 'ClientName', 'Risk_Level']].head(20)
            print("\nAvailable clients (showing first 20):")
            print(unique_clients.to_string(index=False))
            
            client_id = input("\nEnter Client ID: ").strip()
            try:
                # Get the client data as DataFrame, not Series
                client_data = client_df[client_df['ClientID'] == int(client_id)]
                if len(client_data) == 0:
                    print("❌ Client ID not found")
                    return
                selected_clients_df = client_data.head(1)  # Take first match
            except ValueError:
                print("❌ Invalid Client ID - must be a number")
                return
                
        elif choice == "2":
            # Top 5 high-risk
            selected_clients_df = client_df.nlargest(5, 'Overall_Risk_Score').drop_duplicates('ClientID')
            
        elif choice == "3":
            # All critical/high risk
            selected_clients_df = client_df[
                client_df['Risk_Level'].isin(['Critical', 'High'])
            ].drop_duplicates('ClientID').head(10)  # Limit for API usage
            
        else:
            print("❌ Invalid choice")
            return
        
        if len(selected_clients_df) == 0:
            print("❌ No clients selected")
            return
        
        print(f"\n🔄 Generating reports for {len(selected_clients_df)} clients...")
        
        # Convert to list of dictionaries
        client_data_list = []
        for _, client_row in selected_clients_df.iterrows():
            client_data = advisory_engine.prepare_client_data_for_analysis(client_row)
            client_data_list.append(client_data)
        
        # Generate reports
        if len(client_data_list) > 5:
            # Use batch processing for larger sets
            results = advisory_engine.batch_generate_advisories(client_data_list)
        else:
            # Process individually for smaller sets
            results = {}
            for client_data in client_data_list:
                client_name = client_data['client_name']
                advisory = advisory_engine.generate_comprehensive_tax_advisory(client_data)
                filename = advisory_engine.save_advisory_report(advisory, client_name, "tax_advisories")
                results[client_name] = filename
        
        print(f"\n✅ Generated {len(results)} advisory reports")
        
        # Show sample report preview
        if results:
            first_result = list(results.values())[0]
            if isinstance(first_result, str):  # It's a filename
                print(f"\n📋 Sample Report Preview ({first_result}):")
                print("-" * 60)
                try:
                    with open(first_result, 'r', encoding='utf-8') as f:
                        preview = f.read()[:1000]
                        print(preview + "..." if len(preview) >= 1000 else preview)
                except Exception as e:
                    logger.error(f"Could not preview report: {e}")
    
    print(f"\n🎉 Tax Advisory Generation Complete!")
    print("All reports have been saved to the respective directories.")
    print("For implementation guidance, consult with qualified tax professionals.")
if __name__ == "__main__":
    main()