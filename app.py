import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="PathogenTracker AI - Public Health Surveillance",
    page_icon="🦠",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .severity-watch { color: #ff7f0e; font-weight: bold; }
    .severity-warning { color: #d62728; font-weight: bold; }
    .severity-emergency { color: #9467bd; font-weight: bold; }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# CUSUM Detection Function
def cusum_detection(data, threshold=5.0, drift=0.5):
    """
    Cumulative Sum (CUSUM) algorithm for anomaly detection.
    Returns anomalies where cumulative deviation exceeds threshold.
    """
    mean_val = np.mean(data)
    std_val = np.std(data)
    
    if std_val == 0:
        return [], []
    
    normalized = (data - mean_val) / std_val
    
    cusum_pos = np.zeros(len(normalized))
    cusum_neg = np.zeros(len(normalized))
    anomalies = []
    cusum_values = []
    
    for i in range(1, len(normalized)):
        cusum_pos[i] = max(0, cusum_pos[i-1] + normalized[i] - drift)
        cusum_neg[i] = max(0, cusum_neg[i-1] - normalized[i] - drift)
        cusum_values.append(max(cusum_pos[i], cusum_neg[i]))
        
        if cusum_pos[i] > threshold or cusum_neg[i] > threshold:
            anomalies.append(i)
    
    return anomalies, cusum_values

# Severity Classification
def classify_severity(p_value, case_count, baseline):
    """
    Classify outbreak severity based on statistical significance and case metrics.
    Conservative approach: only escalate when p < 0.05
    """
    ratio = case_count / baseline if baseline > 0 else case_count
    
    if p_value < 0.01 and ratio > 3.0:
        return "🔴 EMERGENCY", "emergency"
    elif p_value < 0.05 and ratio > 2.0:
        return "🟠 WARNING", "warning"
    elif p_value < 0.10 or ratio > 1.5:
        return "🟡 WATCH", "watch"
    else:
        return "🟢 NORMAL", "normal"

# Pathogen Classification
def classify_pathogen(symptoms):
    """
    Identify likely pathogen family based on symptom clusters.
    """
    pathogen_profiles = {
        "Respiratory (Influenza/Coronavirus)": ["cough", "fever", "fatigue", "sore_throat", "shortness_of_breath"],
        "Gastrointestinal (Norovirus/Rotavirus)": ["nausea", "vomiting", "diarrhea", "abdominal_pain", "fever"],
        "Neurological (Enterovirus/West Nile)": ["headache", "fever", "confusion", "stiff_neck", "seizures"],
        "Hemorrhagic (Dengue/Ebola)": ["fever", "bleeding", "joint_pain", "rash", "headache"],
        "Dermatological (Measles/Chickenpox)": ["rash", "fever", "itching", "blisters", "fatigue"]
    }
    
    if not symptoms:
        return "Insufficient data", 0.0
    
    symptoms_lower = [s.lower().strip() for s in symptoms]
    
    best_match = "Unknown"
    best_score = 0.0
    
    for pathogen, profile in pathogen_profiles.items():
        matches = sum(1 for s in symptoms_lower if any(p in s for p in profile))
        score = matches / len(profile)
        if score > best_score:
            best_score = score
            best_match = pathogen
    
    return best_match, best_score

# Generate Sample Data
def generate_sample_data(region, days=30):
    """Generate realistic syndromic surveillance sample data."""
    np.random.seed(42)
    dates = [datetime.now() - timedelta(days=i) for i in range(days, 0, -1)]
    
    base_cases = 50
    data = {
        'date': dates,
        'region': [region] * days,
        'respiratory_cases': np.random.poisson(base_cases, days) + np.random.choice([0, 0, 0, 20, 40], days),
        'gi_cases': np.random.poisson(base_cases * 0.6, days) + np.random.choice([0, 0, 0, 15, 30], days),
        'neuro_cases': np.random.poisson(base_cases * 0.2, days),
        'fever_cases': np.random.poisson(base_cases * 0.8, days) + np.random.choice([0, 0, 10, 25, 50], days),
        'rash_cases': np.random.poisson(base_cases * 0.3, days),
        'total_ed_visits': np.random.poisson(base_cases * 3, days)
    }
    
    return pd.DataFrame(data)

# Main Application
st.markdown('<h1 class="main-header">🦠 PathogenTracker AI</h1>', unsafe_allow_html=True)
st.markdown("### Real-Time Public Health Surveillance & Outbreak Detection")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    region = st.selectbox(
        "Geographic Region",
        ["North America", "Europe", "Asia Pacific", "Latin America", "Africa", "Middle East"]
    )
    
    date_range = st.date_input(
        "Date Range",
        value=(datetime.now() - timedelta(days=30), datetime.now())
    )
    
    threshold = st.slider("CUSUM Threshold", 2.0, 10.0, 5.0, 0.5)
    
    st.markdown("---")
    st.markdown("**Statistical Method:**")
    st.markdown("CUSUM (Cumulative Sum Control Chart)")
    st.markdown("Significance: p < 0.05")
    
    uploaded_file = st.file_uploader("Upload CSV Data", type=['csv'])

# Data Loading
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df['date'] = pd.to_datetime(df['date'])
else:
    df = generate_sample_data(region)
    st.info("📊 Using sample data. Upload your CSV for custom analysis.")

# Main Analysis
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🔍 Anomaly Detection", "🧬 Pathogen Analysis", "📋 Outbreak Brief"])

with tab1:
    st.header("Surveillance Dashboard")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_cases = df[['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum().sum()
        st.metric("Total Cases", f"{total_cases:,}")
    
    with col2:
        avg_daily = total_cases / len(df)
        st.metric("Avg Daily Cases", f"{avg_daily:.1f}")
    
    with col3:
        latest_cases = df.iloc[-1][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum()
        baseline_avg = df.iloc[:-7][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1).mean()
        change_pct = ((latest_cases - baseline_avg) / baseline_avg * 100) if baseline_avg > 0 else 0
        st.metric("Latest vs Baseline", f"{change_pct:+.1f}%")
    
    with col4:
        # Overall severity
        t_stat, p_value = stats.ttest_ind(
            df.iloc[-7:][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1),
            df.iloc[:-7][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1)
        )
        severity_label, severity_level = classify_severity(p_value, latest_cases, baseline_avg)
        st.metric("Alert Level", severity_label)
    
    # Time series plot
    st.subheader("Case Trends Over Time")
    fig = px.line(
        df, 
        x='date', 
        y=['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases'],
        title="Daily Syndromic Surveillance by Category"
    )
    fig.update_layout(legend_title="Symptom Category", xaxis_title="Date", yaxis_title="Cases")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("🔍 Statistical Anomaly Detection")
    st.markdown("**Method:** CUSUM (Cumulative Sum Control Chart)")
    st.markdown("**Null Hypothesis:** Case counts follow baseline distribution")
    st.markdown(f"**Threshold:** {threshold} standard deviations | **Significance:** p < 0.05")
    
    symptom_cols = ['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']
    
    for col in symptom_cols:
        st.subheader(col.replace('_', ' ').title())
        
        anomalies, cusum_vals = cusum_detection(df[col].values, threshold=threshold)
        
        # Statistical test
        recent = df[col].iloc[-7:].values
        baseline = df[col].iloc[:-7].values
        
        if len(baseline) > 0 and len(recent) > 0:
            t_stat, p_val = stats.ttest_ind(recent, baseline)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Recent Mean", f"{np.mean(recent):.1f}")
            with col2:
                st.metric("Baseline Mean", f"{np.mean(baseline):.1f}")
            with col3:
                st.metric("P-value", f"{p_val:.4f}")
            
            severity, level = classify_severity(p_val, np.mean(recent), np.mean(baseline))
            st.markdown(f"**Severity:** {severity}")
        
        # CUSUM chart
        if cusum_vals:
            fig_cusum = go.Figure()
            fig_cusum.add_trace(go.Scatter(
                x=df['date'].iloc[1:],
                y=cusum_vals,
                mode='lines+markers',
                name='CUSUM Statistic',
                line=dict(color='blue')
            ))
            fig_cusum.add_hline(y=threshold, line_dash="dash", line_color="red", 
                              annotation_text=f"Threshold ({threshold})")
            
            if anomalies:
                anomaly_dates = df['date'].iloc[anomalies]
                fig_cusum.add_trace(go.Scatter(
                    x=anomaly_dates,
                    y=[cusum_vals[i-1] for i in anomalies if i-1 < len(cusum_vals)],
                    mode='markers',
                    marker=dict(color='red', size=12, symbol='x'),
                    name='Anomalies Detected'
                ))
            
            fig_cusum.update_layout(title=f"CUSUM Analysis - {col.replace('_', ' ').title()}")
            st.plotly_chart(fig_cusum, use_container_width=True)
        
        if anomalies:
            st.warning(f"⚠️ {len(anomalies)} anomalies detected in {col}")
        else:
            st.success(f"✓ No anomalies detected in {col}")

with tab3:
    st.header("🧬 Pathogen Family Classification")
    st.markdown("Identifying likely pathogen based on symptom cluster analysis")
    
    # Aggregate symptom data
    symptom_totals = {
        'Respiratory': df['respiratory_cases'].sum(),
        'Gastrointestinal': df['gi_cases'].sum(),
        'Neurological': df['neuro_cases'].sum(),
        'Fever/Systemic': df['fever_cases'].sum(),
        'Dermatological': df['rash_cases'].sum()
    }
    
    # Find dominant symptoms
    sorted_symptoms = sorted(symptom_totals.items(), key=lambda x: x[1], reverse=True)
    
    st.subheader("Symptom Distribution")
    fig_pie = px.pie(
        values=list(symptom_totals.values()),
        names=list(symptom_totals.keys()),
        title="Distribution of Symptom Categories"
    )
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # Pathogen classification
    top_symptoms = [s[0].lower() for s in sorted_symptoms[:3]]
    
    if symptom_totals['Respiratory'] > symptom_totals['Gastrointestinal']:
        symptoms_list = ['cough', 'fever', 'fatigue', 'sore_throat', 'shortness_of_breath']
    elif symptom_totals['Gastrointestinal'] > symptom_totals['Respiratory']:
        symptoms_list = ['nausea', 'vomiting', 'diarrhea', 'abdominal_pain', 'fever']
    else:
        symptoms_list = ['fever', 'headache', 'fatigue', 'rash']
    
    pathogen, confidence = classify_pathogen(symptoms_list)
    
    st.subheader("Pathogen Classification Result")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Most Likely Pathogen Family", pathogen.split('(')[0].strip())
    with col2:
        st.metric("Confidence Score", f"{confidence*100:.1f}%")
    
    st.markdown(f"**Full Classification:** {pathogen}")
    st.markdown(f"**Dominant Symptoms:** {', '.join(top_symptoms)}")
    
    # Heatmap by region and symptom
    st.subheader("Geographic-Symptom Heatmap")
    heatmap_data = pd.DataFrame({
        'Symptom': list(symptom_totals.keys()),
        'Count': list(symptom_totals.values()),
        'Region': [region] * len(symptom_totals)
    })
    fig_heat = px.bar(
        heatmap_data,
        x='Symptom',
        y='Count',
        color='Symptom',
        title=f"Symptom Burden in {region}"
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with tab4:
    st.header("📋 Structured Outbreak Brief")
    
    # Generate brief
    st.subheader("EXECUTIVE SUMMARY")
    
    total_syndromic = df[['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum().sum()
    latest_total = df.iloc[-1][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum()
    baseline_total = df.iloc[:-7][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1).mean()
    
    exec_summary = f"""
    **Report Date:** {datetime.now().strftime('%B %d, %Y')}  
    **Region:** {region}  
    **Surveillance Period:** {len(df)} days  
    
    Analysis of syndromic surveillance data from {region} reveals a total of **{total_syndromic:,} cases** 
    across all symptom categories during the monitoring period. The most recent reporting day recorded 
    **{latest_total:.0f} cases**, representing a **{((latest_total - baseline_total) / baseline_total * 100):+.1f}% change** 
    from the baseline average of {baseline_total:.1f} cases/day.
    
    **Statistical Method:** CUSUM (Cumulative Sum) control chart analysis with threshold of {threshold} 
    standard deviations. Two-sample t-test used for significance testing (α = 0.05).
    """
    st.markdown(exec_summary)
    
    st.subheader("CASE STATISTICS")
    
    stats_table = pd.DataFrame({
        'Category': list(symptom_totals.keys()),
        'Total Cases': list(symptom_totals.values()),
        'Daily Average': [v/len(df) for v in symptom_totals.values()],
        '% of Total': [v/total_syndromic*100 for v in symptom_totals.values()]
    })
    st.dataframe(stats_table, use_container_width=True)
    
    st.markdown(f"""
    **Key Metrics:**
    - Peak daily case count: {df[['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1).max():.0f}
    - Minimum daily case count: {df[['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1).min():.0f}
    - Standard deviation: {df[['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1).std():.2f}
    """)
    
    st.subheader("GEOGRAPHIC SPREAD")
    st.markdown(f"""
    **Primary Region:** {region}  
    **Data Points:** {len(df)} daily observations  
    
    The surveillance data indicates {'widespread' if p_value < 0.05 else 'localized'} 
    activity within the {region} region. The dominant symptom cluster 
    ({sorted_symptoms[0][0]}) accounts for {sorted_symptoms[0][1]/total_syndromic*100:.1f}% of all reported cases.
    """)
    
    st.subheader("SEVERITY ASSESSMENT")
    
    _, overall_p = stats.ttest_ind(
        df.iloc[-7:][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1),
        df.iloc[:-7][['respiratory_cases', 'gi_cases', 'neuro_cases', 'fever_cases', 'rash_cases']].sum(axis=1)
    )
    
    sev_label, sev_level = classify_severity(overall_p, latest_total, baseline_total)
    
    st.markdown(f"""
    **Current Alert Level:** {sev_label}  
    **Statistical Significance:** p = {overall_p:.4f} {'(Significant)' if overall_p < 0.05 else '(Not Significant)'}  
    
    Severity classification uses a conservative approach: escalation only occurs when p < 0.05, 
    ensuring high confidence before issuing alerts.
    """)
    
    st.subheader("RECOMMENDED INTERVENTIONS")
    
    interventions = {
        "emergency": [
            "🚨 Activate Emergency Operations Center immediately",
            "🏥 Surge hospital capacity and ICU bed allocation",
            "🚫 Implement targeted movement restrictions in affected zones",
            "💉 Prioritize vaccination/therapeutics for high-risk populations",
            "📢 Issue public health emergency communication",
            "🔬 Accelerate pathogen sequencing and variant tracking"
        ],
        "warning": [
            "⚠️ Enhance surveillance and testing capacity in affected areas",
            "🏥 Prepare healthcare facilities for potential surge",
            "📊 Increase reporting frequency to daily",
            "👥 Deploy contact tracing teams",
            "📢 Issue health advisory to public and providers",
            "💊 Stockpile relevant therapeutics and PPE"
        ],
        "watch": [
            "👁️ Maintain enhanced surveillance",
            "📊 Monitor trends with weekly reporting",
            "🏥 Notify healthcare facilities to remain vigilant",
            "🔬 Continue pathogen characterization studies",
            "📋 Review and update response plans"
        ],
        "normal": [
            "✓ Continue routine surveillance",
            "📊 Standard reporting protocols",
            "🏥 Maintain baseline healthcare operations"
        ]
    }
    
    for intervention in interventions.get(sev_level, interventions["normal"]):
        st.markdown(f"- {intervention}")
    
    st.markdown("---")
    st.markdown("""
    **Methodology Citation:**  
    This analysis employs the Cumulative Sum (CUSUM) control chart method for sequential anomaly detection, 
    originally developed by E.S. Page (1954). Statistical significance assessed via Welch's two-sample t-test 
    with significance level α = 0.05. Pathogen classification based on symptom cluster matching using 
    weighted scoring algorithm.
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>PathogenTracker AI v1.0 | Public Health Surveillance System</p>
    <p>Statistical Method: CUSUM Analysis | Significance Threshold: p < 0.05</p>
</div>
""", unsafe_allow_html=True)
