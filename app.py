# -*- coding: utf-8 -*-
"""
Streamlit Frontend for Advanced Transportation Analytics Platform
Beautiful, interactive web interface for transportation cost analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import sys

# Add src directory to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from analyzer import TransportationCostOptimizer
from visualizer import TransportationVisualizer

# Page configuration
st.set_page_config(
    page_title="Transportation Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        margin: 0.5rem 0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    .stButton > button {
        background: linear-gradient(45deg, #3498db, #2980b9);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        background: linear-gradient(45deg, #2980b9, #1f4e79);
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load transportation data with caching"""
    try:
        optimizer = TransportationCostOptimizer()
        if optimizer.load_data():
            return optimizer, True
        return None, False
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, False

def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">Transportation Analytics Platform</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #7f8c8d; margin-bottom: 2rem;">Advanced Cost Analysis and Optimization System</p>', unsafe_allow_html=True)
    
    # Load data
    optimizer, data_loaded = load_data()
    
    if not data_loaded:
        st.error("Could not load transportation data. Please ensure data files exist in the data/ directory.")
        st.info("Run `python src/data_generation.py` to generate sample data.")
        return
    
    # Sidebar
    with st.sidebar:
        st.markdown("## Control Panel")
        
        # Analysis type selection
        analysis_type = st.selectbox(
            "Select Analysis Type:",
            ["Cost Analysis", "Route Optimization", "Company Performance", "Savings Opportunities"],
            index=0
        )
        
        # Filters
        st.markdown("### Filters")
        
        # Service level filter
        service_levels = ["All Service Levels"] + list(optimizer.analysis_df['Service Level'].unique())
        selected_service = st.selectbox("Service Level:", service_levels)
        
        # Transportation mode filter
        modes = ["All Modes"] + list(optimizer.analysis_df['Mode of Transportation'].unique())
        selected_mode = st.selectbox("Transportation Mode:", modes)
        
        # Company filter
        companies = ["All Companies"] + [f"Company {i}" for i in sorted(optimizer.analysis_df['Company ID'].unique())]
        selected_company = st.selectbox("Company:", companies)
        
        # Apply filters
        filtered_df = optimizer.analysis_df.copy()
        
        if selected_service != "All Service Levels":
            filtered_df = filtered_df[filtered_df['Service Level'] == selected_service]
        
        if selected_mode != "All Modes":
            filtered_df = filtered_df[filtered_df['Mode of Transportation'] == selected_mode]
        
        if selected_company != "All Companies":
            company_id = int(selected_company.split()[-1])
            filtered_df = filtered_df[filtered_df['Company ID'] == company_id]
        
        # Quick actions
        st.markdown("### Quick Actions")
        if st.button("Refresh Data"):
            st.cache_data.clear()
            st.rerun()
        
        if st.button("Generate Report"):
            st.info("Report generation started...")
    
    # Main content
    # Key Metrics
    st.markdown("## Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Routes</div>
            <div class="metric-value">{len(filtered_df):,}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        avg_cost = filtered_df['Total_Cost'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Average Cost</div>
            <div class="metric-value">${avg_cost:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        max_savings = filtered_df['Potential_Savings'].max()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Max Savings</div>
            <div class="metric-value">${max_savings:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        total_companies = filtered_df['Company ID'].nunique()
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Companies</div>
            <div class="metric-value">{total_companies}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Charts section
    st.markdown("## Analysis Charts")
    
    if analysis_type == "Cost Analysis":
        # Cost analysis charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Service level costs
            service_costs = filtered_df.groupby('Service Level')['Total_Cost'].mean().reset_index()
            fig1 = px.bar(
                service_costs,
                x='Service Level',
                y='Total_Cost',
                title='Average Cost by Service Level',
                color='Service Level',
                color_discrete_sequence=['#3498db', '#e74c3c', '#27ae60']
            )
            fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Transportation mode costs
            mode_costs = filtered_df.groupby('Mode of Transportation')['Total_Cost'].sum().reset_index()
            fig2 = px.pie(
                mode_costs,
                values='Total_Cost',
                names='Mode of Transportation',
                title='Cost Distribution by Transportation Mode'
            )
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig2, use_container_width=True)
    
    elif analysis_type == "Route Optimization":
        # Route analysis charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Top expensive routes
            route_costs = filtered_df.groupby(['Origin', 'Destination'])['Total_Cost'].mean().reset_index()
            route_costs = route_costs.sort_values('Total_Cost', ascending=False).head(10)
            route_costs['Route'] = route_costs['Origin'] + ' -> ' + route_costs['Destination']
            
            fig1 = px.bar(
                route_costs,
                x='Total_Cost',
                y='Route',
                title='Top 10 Most Expensive Routes',
                orientation='h',
                color='Total_Cost',
                color_continuous_scale='Reds'
            )
            fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Cost vs Distance
            fig2 = px.scatter(
                filtered_df,
                x='Distance btw',
                y='Total_Cost',
                color='Service Level',
                title='Cost vs Distance Analysis',
                hover_data=['Origin', 'Destination']
            )
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig2, use_container_width=True)
    
    elif analysis_type == "Company Performance":
        # Company performance charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Company cost vs delay
            company_perf = filtered_df.groupby('Company ID').agg({
                'Total_Cost': 'mean',
                'Average_Delay': 'mean'
            }).reset_index()
            
            fig1 = px.scatter(
                company_perf,
                x='Total_Cost',
                y='Average_Delay',
                title='Company Performance: Cost vs Delay',
                hover_data=['Company ID'],
                color='Total_Cost',
                color_continuous_scale='Viridis'
            )
            fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Company ranking
            company_ranking = filtered_df.groupby('Company ID')['Total_Cost'].mean().reset_index()
            company_ranking = company_ranking.sort_values('Total_Cost')
            company_ranking['Company'] = 'Company ' + company_ranking['Company ID'].astype(str)
            
            fig2 = px.bar(
                company_ranking,
                x='Company',
                y='Total_Cost',
                title='Company Cost Ranking'
            )
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig2, use_container_width=True)
    
    else:  # Savings Opportunities
        # Savings analysis charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Top savings opportunities
            savings_data = filtered_df[filtered_df['Potential_Savings'] > 0].nlargest(10, 'Potential_Savings')
            savings_data['Route'] = savings_data['Origin'] + ' -> ' + savings_data['Destination']
            
            fig1 = px.bar(
                savings_data,
                x='Potential_Savings',
                y='Route',
                title='Top 10 Savings Opportunities',
                orientation='h',
                color='Potential_Savings',
                color_continuous_scale='Greens'
            )
            fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig1, use_container_width=True)
        
        with col2:
            # Savings distribution
            fig2 = px.histogram(
                filtered_df,
                x='Potential_Savings',
                title='Savings Distribution',
                nbins=20
            )
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig2, use_container_width=True)
    
    # Data table
    st.markdown("## Data Overview")
    
    # Show sample data
    sample_data = filtered_df[['Origin', 'Destination', 'Service Level', 'Mode of Transportation', 'Total_Cost', 'Potential_Savings']].head(20)
    st.dataframe(sample_data, use_container_width=True)
    
    # Download button
    csv = filtered_df.to_csv(index=False)
    st.download_button(
        label="Download Filtered Data as CSV",
        data=csv,
        file_name=f"transportation_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #7f8c8d; margin-top: 2rem;">
        <p>Advanced Transportation Analytics Platform - Where AI meets Logistics</p>
        <p>© 2025 - All Rights Reserved</p>
    </div>
    """, unsafe_allow_html=True)

# Streamlit automatically runs the app when using 'streamlit run app.py'
# No need for main() function call