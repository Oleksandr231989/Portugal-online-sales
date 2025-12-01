"""
Portugal Online Sales Allocation Tool
======================================
A Streamlit application for outlier detection and online sales allocation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Portugal Online Sales Allocation",
    page_icon="🇵🇹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS - SKU tabs styling (like sales_goals_app.py)
# ============================================================================
st.markdown(
    """
<style>
    /* Make SKU Navigation tabs scrollable */
    div[role="tablist"] {
        overflow-x: auto;
        white-space: nowrap;
        display: flex;
        flex-wrap: nowrap;
    }
    div[role="tablist"] > div {
        display: inline-block;
        flex: 0 0 auto;
    }
    /* Style for better tab visibility */
    .stTabs [role="tab"] {
        padding: 10px 24px;
        margin-right: 8px;
        border-radius: 8px 8px 0 0;
        background-color: #f0f2f6;
        color: #4b5563;
        font-weight: 500;
        font-size: 16px;
    }
    .stTabs [role="tab"][aria-selected="true"] {
        background-color: #ffffff;
        border-bottom: 3px solid #ff4b4b;
        color: #ff4b4b;
        font-weight: 600;
    }
    .stTabs [role="tab"]:hover {
        background-color: #e5e7eb;
        color: #1f2937;
    }
</style>
    """,
    unsafe_allow_html=True
)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_statistics(data: pd.Series) -> dict:
    """Calculate comprehensive statistics for a numeric series."""
    return {
        'count': len(data),
        'mean': data.mean(),
        'median': data.median(),
        'std': data.std(),
        'min': data.min(),
        'max': data.max(),
        'q1': data.quantile(0.25),
        'q3': data.quantile(0.75),
        'iqr': data.quantile(0.75) - data.quantile(0.25),
        'skewness': data.skew(),
        'kurtosis': data.kurtosis()
    }


def identify_outliers_by_percentile(data: pd.Series, top_percent: float) -> pd.Series:
    """Identify outliers based on top percentile threshold."""
    threshold = data.quantile(1 - (top_percent / 100))
    return data >= threshold


def identify_outliers_iqr(data: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Identify outliers using IQR method."""
    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + (multiplier * iqr)
    return data > upper_bound


def create_distribution_plot(data: pd.Series, threshold: float, column_name: str) -> go.Figure:
    """Create an interactive histogram with outlier threshold line."""
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=data,
        nbinsx=50,
        name='Distribution',
        marker=dict(
            color='rgba(102, 126, 234, 0.6)',
            line=dict(color='rgba(102, 126, 234, 1)', width=1)
        ),
        hovertemplate='Range: %{x}<br>Count: %{y}<extra></extra>'
    ))
    
    fig.add_vline(
        x=threshold,
        line=dict(color='#f87171', width=3, dash='dash'),
        annotation_text=f'Outlier Threshold: {threshold:,.2f}',
        annotation_position='top right',
        annotation_font=dict(color='#f87171', size=12)
    )
    
    fig.update_layout(
        title=dict(text=f'📊 Distribution of {column_name}', font=dict(size=18)),
        xaxis_title=column_name,
        yaxis_title='Frequency',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        height=400,
        margin=dict(t=60, b=40, l=40, r=40)
    )
    
    fig.update_xaxes(gridcolor='rgba(255,255,255,0.1)', zeroline=False)
    fig.update_yaxes(gridcolor='rgba(255,255,255,0.1)', zeroline=False)
    
    return fig


def create_box_plot(data: pd.Series, outlier_mask: pd.Series, column_name: str, 
                    threshold: float, method: str = "IQR", multiplier: float = 1.5) -> go.Figure:
    """Create an educational-style horizontal box plot with annotations."""
    
    q1 = data.quantile(0.25)
    q2 = data.quantile(0.50)
    q3 = data.quantile(0.75)
    iqr = q3 - q1
    
    lower_whisker = max(data.min(), q1 - multiplier * iqr)
    upper_whisker = min(data.max(), q3 + multiplier * iqr)
    
    fig = go.Figure()
    
    fig.add_trace(go.Box(
        x=data,
        name='',
        orientation='h',
        marker=dict(color='#a855f7', size=10, line=dict(color='white', width=1)),
        line=dict(color='#be185d', width=2),
        fillcolor='rgba(244, 114, 182, 0.5)',
        boxmean=False,
        boxpoints='outliers',
        whiskerwidth=0.7,
        hoverinfo='skip',
        showlegend=False
    ))
    
    outlier_values = data[outlier_mask]
    if len(outlier_values) > 0:
        fig.add_trace(go.Scatter(
            x=outlier_values,
            y=[0] * len(outlier_values),
            mode='markers',
            name=f'Selected Outliers ({len(outlier_values)})',
            marker=dict(color='#a855f7', size=12, line=dict(color='white', width=1)),
            hovertemplate='<b>Outlier</b><br>Value: %{x:,.0f}<extra></extra>'
        ))
    
    fig.add_vline(
        x=threshold,
        line=dict(color='#ef4444', width=2, dash='dash'),
        annotation_text=f'Threshold: {threshold:,.0f}',
        annotation_position='top',
        annotation_font=dict(color='#ef4444', size=10)
    )
    
    fig.update_layout(
        title=dict(text=f'📦 Box Plot - {column_name}', font=dict(size=16, color='#1e293b'), x=0.5, xanchor='center'),
        xaxis_title=column_name,
        template='plotly_white',
        paper_bgcolor='rgba(255,255,255,1)',
        plot_bgcolor='rgba(255,255,255,1)',
        showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5, font=dict(size=11)),
        height=400,
        margin=dict(t=60, b=40, l=40, r=40)
    )
    
    fig.update_xaxes(gridcolor='rgba(229, 231, 235, 0.8)', zeroline=False, showline=True, linecolor='rgba(209, 213, 219, 1)', tickformat=',')
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, range=[-0.6, 0.7])
    
    return fig


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application entry point."""
    
    # Header
    st.title("🇵🇹 Portugal Online Sales Allocation")
    st.markdown("*Outlier detection and online sales allocation tool*")
    
    st.divider()
    
    # ========================================================================
    # SIDEBAR CONFIGURATION
    # ========================================================================
    
    # Initialize session state for per-SKU settings and outlier data
    if 'sku_settings' not in st.session_state:
        st.session_state.sku_settings = {}
    if 'outlier_data' not in st.session_state:
        st.session_state.outlier_data = {}
    if 'uploaded_df' not in st.session_state:
        st.session_state.uploaded_df = None
    if 'sales_column_name' not in st.session_state:
        st.session_state.sales_column_name = None
    
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.divider()
        st.subheader("📊 Visualization Options")
        
        show_distribution = st.checkbox("Distribution Plot", value=True)
        show_boxplot = st.checkbox("Box Plot", value=True)
        
        st.divider()
        st.subheader("ℹ️ How to use")
        st.markdown("""
        1. Upload your Excel file
        2. Use **Outliers Detection** to identify outliers
        3. Use **Online Sales Allocation** to allocate sales
        """)
    
    # ========================================================================
    # MAIN NAVIGATION - TOP LEVEL TABS
    # ========================================================================
    main_tabs = st.tabs(["🔍 Outliers Detection", "📊 Online Sales Allocation"])
    
    # ==========================================================================
    # TAB 1: OUTLIERS DETECTION
    # ==========================================================================
    with main_tabs[0]:
        st.subheader("📁 Step 1: Upload Your Data")
        
        # Provide two options for loading data
        upload_method = st.radio(
            "Choose how to load your data:",
            options=["Upload File", "Enter File Path"],
            horizontal=True,
            key="outlier_upload_method"
        )
        
        uploaded_file = None
        
        if upload_method == "Upload File":
            uploaded_file = st.file_uploader(
                "Choose an Excel file",
                type=['xlsx', 'xls'],
                key="outlier_file_uploader"
            )
            
            if uploaded_file is None:
                st.info("👆 Click 'Browse files' or drag and drop your Excel file here.")
                st.stop()
        else:
            file_path = st.text_input(
                "Enter the full path to your Excel file:",
                placeholder=r"C:\Users\...\your_file.xlsx",
                key="outlier_file_path"
            )
            
            if file_path:
                import os
                if os.path.exists(file_path) and file_path.endswith(('.xlsx', '.xls')):
                    uploaded_file = file_path
                else:
                    st.error("❌ File not found or invalid file type. Please check the path.")
                    st.stop()
            else:
                st.info("👆 Enter the full path to your Excel file (e.g., C:\\Users\\...\\data.xlsx)")
                st.stop()
        
        # ========================================================================
        # DATA LOADING AND PREVIEW
        # ========================================================================
        try:
            if isinstance(uploaded_file, str):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
                
            st.session_state.uploaded_df = df.copy()
                
            st.success(f"✅ Successfully loaded **{len(df):,}** rows and **{len(df.columns)}** columns")
            
            with st.expander("👀 Preview Data", expanded=False):
                st.dataframe(df.head(20), use_container_width=True)
                st.caption(f"**Available columns:** {', '.join(df.columns.tolist())}")
            
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
            st.stop()
        
        st.divider()
        
        # ========================================================================
        # COLUMN SELECTION
        # ========================================================================
        st.subheader("🎯 Step 2: Select Columns")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        text_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        if not numeric_cols:
            st.error("❌ No numeric columns found in the data!")
            st.stop()
        
        # Column selections
        col1, col2 = st.columns(2)
        
        with col1:
            sales_column = st.selectbox(
                "Select Product Sales Column",
                options=numeric_cols,
                index=numeric_cols.index('Product sales') if 'Product sales' in numeric_cols else 0,
                help="Choose the column containing PRODUCT sales values",
                key="outlier_sales_column"
            )
        
        with col2:
            market_sales_column = st.selectbox(
                "Select Market Sales Column",
                options=numeric_cols,
                index=numeric_cols.index('Market sales') if 'Market sales' in numeric_cols else 0,
                help="Choose the column containing MARKET sales values",
                key="market_sales_column_select"
            )
        
        st.session_state.sales_column_name = sales_column
        st.session_state.market_sales_column = market_sales_column
        
        sku_column = 'SKU' if 'SKU' in df.columns else None
        region_column = 'Region' if 'Region' in df.columns else None
        
        if sku_column and region_column:
            st.info(f"✅ Auto-detected columns: **SKU** and **Region**")
        
        # ========================================================================
        # SKU FILTER - BOOKMARK/TAB STYLE NAVIGATION
        # ========================================================================
        filtered_df = df.copy()
        selected_sku = None
        
        if sku_column:
            st.subheader("🔍 Step 2b: Select SKU")
            
            unique_skus = sorted(df[sku_column].dropna().unique().tolist())
            
            if len(unique_skus) > 0:
                sku_tabs = st.tabs(unique_skus)
                
                for i, (tab, selected_sku) in enumerate(zip(sku_tabs, unique_skus)):
                    with tab:
                        filtered_df = df[df[sku_column] == selected_sku].copy()
                        
                        st.divider()
                        
                        st.markdown("#### 📊 Configure Outlier Detection")
                        
                        if selected_sku not in st.session_state.sku_settings:
                            st.session_state.sku_settings[selected_sku] = {
                                'method': 'Top Percentile',
                                'top_percent': 5,
                                'iqr_multiplier': 1.5,
                                'top_n_regions': 1
                            }
                        
                        sku_key = str(selected_sku).replace(" ", "_").replace(".", "_")
                        current_settings = st.session_state.sku_settings[selected_sku]
                        
                        config_cols = st.columns([1, 1])
                        
                        with config_cols[0]:
                            # Determine the index based on current method
                            method_options = ["Top Percentile", "IQR Method", "Top N Regions"]
                            if current_settings['method'] == 'Top Percentile':
                                method_index = 0
                            elif current_settings['method'] == 'IQR Method':
                                method_index = 1
                            else:
                                method_index = 2
                            
                            outlier_method = st.radio(
                                "Outlier Detection Method",
                                options=method_options,
                                index=method_index,
                                key=f"method_{sku_key}_{i}",
                                help="Choose how to identify outliers"
                            )
                            st.session_state.sku_settings[selected_sku]['method'] = outlier_method
                        
                        with config_cols[1]:
                            if outlier_method == "Top Percentile":
                                top_percent = st.slider(
                                    "Top % Threshold",
                                    min_value=1,
                                    max_value=25,
                                    value=current_settings['top_percent'],
                                    step=1,
                                    key=f"top_pct_{sku_key}_{i}",
                                    help="Products in this top percentage will be marked as outliers"
                                )
                                st.session_state.sku_settings[selected_sku]['top_percent'] = top_percent
                                iqr_multiplier = current_settings['iqr_multiplier']
                                top_n_regions = current_settings.get('top_n_regions', 1)
                            elif outlier_method == "IQR Method":
                                iqr_multiplier = st.slider(
                                    "IQR Multiplier",
                                    min_value=1.0,
                                    max_value=3.0,
                                    value=current_settings['iqr_multiplier'],
                                    step=0.1,
                                    key=f"iqr_mult_{sku_key}_{i}",
                                    help="1.5 = mild outliers, 3.0 = extreme outliers"
                                )
                                st.session_state.sku_settings[selected_sku]['iqr_multiplier'] = iqr_multiplier
                                top_percent = current_settings['top_percent']
                                top_n_regions = current_settings.get('top_n_regions', 1)
                            else:  # Top N Regions
                                max_regions = len(filtered_df)
                                top_n_regions = st.number_input(
                                    "Number of Top Regions",
                                    min_value=1,
                                    max_value=max(1, max_regions),
                                    value=min(current_settings.get('top_n_regions', 1), max_regions),
                                    step=1,
                                    key=f"top_n_{sku_key}_{i}",
                                    help="Select the exact number of top regions to mark as outliers"
                                )
                                st.session_state.sku_settings[selected_sku]['top_n_regions'] = top_n_regions
                                top_percent = current_settings['top_percent']
                                iqr_multiplier = current_settings['iqr_multiplier']
                        
                        st.divider()
                        
                        # ==============================================================
                        # OUTLIER DETECTION
                        # ==============================================================
                        sales_data = filtered_df[sales_column].dropna()
                        
                        if len(sales_data) == 0:
                            st.warning("No sales data available for this SKU.")
                            continue
                        
                        if outlier_method == "Top Percentile":
                            threshold = sales_data.quantile(1 - (top_percent / 100))
                            outlier_mask = identify_outliers_by_percentile(sales_data, top_percent)
                            method_description = f"Top {top_percent}% of sales values"
                        elif outlier_method == "IQR Method":
                            q1 = sales_data.quantile(0.25)
                            q3 = sales_data.quantile(0.75)
                            iqr = q3 - q1
                            threshold = q3 + (iqr_multiplier * iqr)
                            outlier_mask = identify_outliers_iqr(sales_data, iqr_multiplier)
                            method_description = f"IQR Method (multiplier: {iqr_multiplier})"
                        else:  # Top N Regions
                            # Sort by sales and mark top N as outliers
                            sorted_indices = sales_data.sort_values(ascending=False).index
                            top_n_indices = sorted_indices[:int(top_n_regions)]
                            # Create a pandas Series for consistency with other methods
                            outlier_mask = pd.Series(sales_data.index.isin(top_n_indices), index=sales_data.index)
                            # Threshold is the minimum value among the top N regions
                            threshold = sales_data[outlier_mask].min() if outlier_mask.any() else sales_data.max()
                            method_description = f"Top {int(top_n_regions)} region(s) by sales"
                        
                        stats = calculate_statistics(sales_data)
                        outlier_count = outlier_mask.sum()
                        outlier_pct = (outlier_count / len(sales_data)) * 100
                        
                        # Store outlier data in session state for Tab 2
                        outlier_sales = sales_data[outlier_mask].sum() if outlier_count > 0 else 0
                        total_sales = sales_data.sum()
                        
                        # Get ALL regions with full details
                        all_regions_df = filtered_df.loc[sales_data.index].copy()
                        all_regions_df['Is_Outlier'] = outlier_mask.values
                        
                        # Get market sales column name from session state
                        mkt_sales_col = st.session_state.get('market_sales_column', None)
                        
                        # Calculate Country MS (SKU level)
                        total_product_sales = filtered_df[sales_column].sum()
                        total_market_sales = filtered_df[mkt_sales_col].sum() if mkt_sales_col and mkt_sales_col in filtered_df.columns else 0
                        country_ms = (total_product_sales / total_market_sales * 100) if total_market_sales > 0 else 0
                        
                        # Build ALL regions data
                        temp_regions_data = []
                        total_online_sales_sku = 0
                        total_normal_product_sales = 0
                        total_normal_market_sales = 0
                        total_diff_market_sales_sku = 0
                        
                        if len(all_regions_df) > 0:
                            for idx, row in all_regions_df.iterrows():
                                product_sales_val = float(row[sales_column]) if sales_column in all_regions_df.columns else 0
                                market_sales_val = float(row[mkt_sales_col]) if mkt_sales_col and mkt_sales_col in all_regions_df.columns else 0
                                region_val = row['Region'] if 'Region' in all_regions_df.columns else 'N/A'
                                is_outlier = row['Is_Outlier']
                                
                                # Calculate Adjusted MS
                                if is_outlier:
                                    adjusted_ms = country_ms
                                else:
                                    adjusted_ms = (product_sales_val / market_sales_val * 100) if market_sales_val > 0 else 0
                                
                                # Calculate Adjusted product sales
                                adjusted_product_sales = market_sales_val * (adjusted_ms / 100)
                                
                                # Calculate Online sales
                                online_sales = product_sales_val - adjusted_product_sales
                                # Round to avoid floating-point errors (set near-zero values to 0)
                                if abs(online_sales) < 0.01:
                                    online_sales = 0
                                
                                # Calculate Adjusted Market sales (Market sales - Online sales)
                                adjusted_market_sales = market_sales_val - online_sales
                                
                                diff_market_sales = market_sales_val - adjusted_market_sales
                                # Round to avoid floating-point errors
                                if abs(diff_market_sales) < 0.01:
                                    diff_market_sales = 0
                                
                                total_online_sales_sku += online_sales
                                total_diff_market_sales_sku += diff_market_sales
                                if not is_outlier:
                                    total_normal_product_sales += product_sales_val
                                    total_normal_market_sales += market_sales_val
                                
                                temp_regions_data.append({
                                    'region_val': region_val,
                                    'is_outlier': is_outlier,
                                    'product_sales_val': product_sales_val,
                                    'market_sales_val': market_sales_val,
                                    'adjusted_ms': adjusted_ms,
                                    'adjusted_product_sales': adjusted_product_sales,
                                    'online_sales': online_sales,
                                    'adjusted_market_sales': adjusted_market_sales,
                                    'diff_market_sales': diff_market_sales
                                })
                        
                        # Second pass: calculate distributed online sales, final product sales, and final market sales
                        all_regions_data = []
                        for region_info in temp_regions_data:
                            # Distribute online sales to normal regions based on product sales share
                            if region_info['is_outlier']:
                                distributed_online_sales = 0
                            else:
                                share = region_info['product_sales_val'] / total_normal_product_sales if total_normal_product_sales > 0 else 0
                                distributed_online_sales = total_online_sales_sku * share
                            
                            # Calculate Final product sales
                            if region_info['is_outlier']:
                                final_product_sales = region_info['adjusted_product_sales']
                            else:
                                final_product_sales = region_info['adjusted_product_sales'] + distributed_online_sales
                            
                            # Calculate Final Market sales
                            # For Outliers: Adjusted Market sales
                            # For Normal: Market sales + allocated share of total Diff Market vs Adjusted (based on market sales share)
                            if region_info['is_outlier']:
                                final_market_sales = region_info['adjusted_market_sales']
                            else:
                                market_share = region_info['market_sales_val'] / total_normal_market_sales if total_normal_market_sales > 0 else 0
                                allocated_market_diff = total_diff_market_sales_sku * market_share
                                final_market_sales = region_info['market_sales_val'] + allocated_market_diff
                            
                            region_data = {
                                'SKU': selected_sku,
                                'Region': region_info['region_val'],
                                'Outlier_status': '🔴 Outlier' if region_info['is_outlier'] else '🟢 Normal',
                                'Product sales': region_info['product_sales_val'],
                                'Market sales': region_info['market_sales_val'],
                                'Country MS': country_ms,
                                'Adjusted MS': region_info['adjusted_ms'],
                                'Adjusted product sales': region_info['adjusted_product_sales'],
                                'Online sales': region_info['online_sales'],
                                'Distributed online sales': distributed_online_sales,
                                'Final product sales': final_product_sales,
                                'Adjusted Market sales': region_info['adjusted_market_sales'],
                                'Diff Market vs Adjusted': region_info['diff_market_sales'],
                                'Final Market sales': final_market_sales
                            }
                            all_regions_data.append(region_data)
                        
                        st.session_state.outlier_data[selected_sku] = {
                            'outlier_count': int(outlier_count),
                            'total_count': len(sales_data),
                            'outlier_sales': float(outlier_sales),
                            'total_sales': float(total_sales),
                            'threshold': float(threshold),
                            'method': outlier_method,
                            'country_ms': float(country_ms),
                            'all_regions': all_regions_data
                        }
                        
                        # ==============================================================
                        # METRICS DISPLAY
                        # ==============================================================
                        st.markdown("#### 📈 Key Metrics")
                        
                        metric_cols = st.columns(5)
                        
                        with metric_cols[0]:
                            st.metric(label="Total Records", value=f"{len(sales_data):,}")
                        
                        with metric_cols[1]:
                            st.metric(label="Outliers Detected", value=f"{outlier_count:,}", delta=f"{outlier_pct:.1f}%")
                        
                        with metric_cols[2]:
                            st.metric(label="Threshold Value", value=f"{threshold:,.2f}")
                        
                        with metric_cols[3]:
                            st.metric(label="Mean Sales", value=f"{stats['mean']:,.2f}")
                        
                        with metric_cols[4]:
                            st.metric(label="Max Sales", value=f"{stats['max']:,.2f}")
                        
                        st.info(f"**Detection Method:** {method_description} | **Threshold:** Products with sales ≥ {threshold:,.2f} are classified as outliers")
                        
                        st.divider()
                        
                        # ==============================================================
                        # VISUALIZATIONS
                        # ==============================================================
                        st.markdown("#### 📊 Visual Analysis")
                        
                        if show_distribution or show_boxplot:
                            viz_cols = st.columns(2)
                            
                            if show_distribution:
                                with viz_cols[0]:
                                    dist_fig = create_distribution_plot(sales_data, threshold, sales_column)
                                    st.plotly_chart(dist_fig, use_container_width=True, key=f"dist_{sku_key}_{i}")
                            
                            if show_boxplot:
                                with viz_cols[1]:
                                    if outlier_method == "Top Percentile":
                                        box_fig = create_box_plot(sales_data, outlier_mask, sales_column, threshold=threshold, method="Percentile", multiplier=1.5)
                                    else:
                                        box_fig = create_box_plot(sales_data, outlier_mask, sales_column, threshold=threshold, method="IQR", multiplier=iqr_multiplier)
                                    st.plotly_chart(box_fig, use_container_width=True, key=f"box_{sku_key}_{i}")
                        
                        st.divider()
                        
                        # ==============================================================
                        # OUTLIER DATA TABLE
                        # ==============================================================
                        st.markdown("#### 🔴 Detected Outliers")
                        
                        df_with_outliers = filtered_df.loc[sales_data.index].copy()
                        df_with_outliers['Is_Outlier'] = outlier_mask.values
                        df_with_outliers['Outlier_Status'] = df_with_outliers['Is_Outlier'].map({True: '🔴 Outlier', False: '🟢 Normal'})
                        
                        filter_option = st.radio(
                            "Show:",
                            options=["All Data", "Outliers Only", "Normal Only"],
                            horizontal=True,
                            key=f"filter_{sku_key}_{i}"
                        )
                        
                        if filter_option == "Outliers Only":
                            display_df = df_with_outliers[df_with_outliers['Is_Outlier']]
                        elif filter_option == "Normal Only":
                            display_df = df_with_outliers[~df_with_outliers['Is_Outlier']]
                        else:
                            display_df = df_with_outliers
                        
                        display_df = display_df.sort_values(sales_column, ascending=False)
                        
                        cols_to_show = []
                        if sku_column:
                            cols_to_show.append(sku_column)
                        if region_column:
                            cols_to_show.append(region_column)
                        cols_to_show.extend([sales_column, 'Outlier_Status'])
                        
                        st.dataframe(display_df[cols_to_show].head(100), use_container_width=True, height=400)
                        
                        if outlier_count > 0:
                            outlier_values = sales_data[outlier_mask]
                            
                            st.markdown("#### 📊 Outlier Statistics")
                            
                            stat_cols = st.columns(4)
                            
                            with stat_cols[0]:
                                st.metric("Min Outlier Value", f"{outlier_values.min():,.2f}")
                            
                            with stat_cols[1]:
                                st.metric("Max Outlier Value", f"{outlier_values.max():,.2f}")
                            
                            with stat_cols[2]:
                                st.metric("Mean Outlier Value", f"{outlier_values.mean():,.2f}")
                            
                            with stat_cols[3]:
                                total_outlier_sales = outlier_values.sum()
                                total_sales = sales_data.sum()
                                pct_of_total = (total_outlier_sales / total_sales) * 100
                                st.metric("% of Total Sales", f"{pct_of_total:.1f}%")
            else:
                st.warning("⚠️ No SKUs found in the data")
                st.stop()
    
    # ==========================================================================
    # TAB 2: ONLINE SALES ALLOCATION
    # ==========================================================================
    with main_tabs[1]:
        st.subheader("📊 Online Sales Allocation")
        
        if not st.session_state.outlier_data:
            st.warning("⚠️ No outlier data available. Please complete the **Outliers Detection** step first.")
            st.info("👈 Go to the **Outliers Detection** tab, upload your data, and analyze each SKU to identify outliers.")
            st.stop()
        
        # ==========================================================================
        # STEP 1: ALL REGIONS TABLE WITH OUTLIER STATUS
        # ==========================================================================
        st.markdown("#### 📋 Step 1: All Regions Summary")
        
        all_regions_list = []
        for sku, data in st.session_state.outlier_data.items():
            for region in data.get('all_regions', []):
                all_regions_list.append(region)
        
        if all_regions_list:
            regions_df = pd.DataFrame(all_regions_list)
            
            total_regions = len(regions_df)
            outlier_regions = len(regions_df[regions_df['Outlier_status'] == '🔴 Outlier'])
            total_outlier_sales = regions_df[regions_df['Outlier_status'] == '🔴 Outlier']['Product sales'].sum()
            unique_skus = regions_df['SKU'].nunique()
            
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Total SKUs", unique_skus)
            with metric_cols[1]:
                st.metric("Total Regions", f"{total_regions:,}")
            with metric_cols[2]:
                st.metric("Outlier Regions", f"{outlier_regions:,}")
            with metric_cols[3]:
                st.metric("Total Outlier Sales", f"{total_outlier_sales:,.0f}")
            
            st.divider()
            
            filter_option = st.radio(
                "Show:",
                options=["All Regions", "Outliers Only", "Normal Only"],
                horizontal=True,
                key="tab2_filter"
            )
            
            if filter_option == "Outliers Only":
                display_df = regions_df[regions_df['Outlier_status'] == '🔴 Outlier'].copy()
            elif filter_option == "Normal Only":
                display_df = regions_df[regions_df['Outlier_status'] == '🟢 Normal'].copy()
            else:
                display_df = regions_df.copy()
            
            display_df = display_df.sort_values(by=['SKU', 'Product sales'], ascending=[True, False])
            
            display_formatted = display_df.copy()
            display_formatted['Product sales'] = display_formatted['Product sales'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Market sales'] = display_formatted['Market sales'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Country MS'] = display_formatted['Country MS'].apply(lambda x: f"{x:.2f}%")
            display_formatted['Adjusted MS'] = display_formatted['Adjusted MS'].apply(lambda x: f"{x:.2f}%")
            display_formatted['Adjusted product sales'] = display_formatted['Adjusted product sales'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Online sales'] = display_formatted['Online sales'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Distributed online sales'] = display_formatted['Distributed online sales'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Final product sales'] = display_formatted['Final product sales'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Adjusted Market sales'] = display_formatted['Adjusted Market sales'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Diff Market vs Adjusted'] = display_formatted['Diff Market vs Adjusted'].apply(lambda x: f"{x:,.0f}")
            display_formatted['Final Market sales'] = display_formatted['Final Market sales'].apply(lambda x: f"{x:,.0f}")
            
            st.dataframe(display_formatted, use_container_width=True, hide_index=True)
            
            # Export to Excel button
            st.divider()
            
            import io
            
            buffer = io.BytesIO()
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                display_df.to_excel(writer, sheet_name='Online Sales Allocation', index=False)
            
            st.download_button(
                label="📥 Export to Excel",
                data=buffer.getvalue(),
                file_name="portugal_online_sales_allocation.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
            
            # ==========================================================================
            # COLUMN EXPLANATIONS
            # ==========================================================================
            st.divider()
            with st.expander("📖 Column Calculations Explained", expanded=False):
                st.markdown("""
                **How each column is calculated:**
                
                | Column | Calculation |
                |--------|-------------|
                | **SKU** | Product SKU identifier |
                | **Region** | Region name from the data |
                | **Outlier_status** | 🔴 Outlier if region sales exceed threshold, 🟢 Normal otherwise |
                | **Product sales** | Original product sales from uploaded file |
                | **Market sales** | Original market sales from uploaded file |
                | **Country MS** | (Total Product Sales for SKU ÷ Total Market Sales for SKU) × 100% |
                | **Adjusted MS** | For Normal: (Product sales ÷ Market sales) × 100%; For Outliers: Country MS |
                | **Adjusted product sales** | Market sales × (Adjusted MS ÷ 100) |
                | **Online sales** | Product sales − Adjusted product sales |
                | **Distributed online sales** | For Outliers: 0; For Normal: Total Online Sales for SKU × (Region Product Sales ÷ Total Normal Regions Product Sales) |
                | **Final product sales** | For Normal: Adjusted product sales + Distributed online sales; For Outliers: Adjusted product sales |
                | **Adjusted Market sales** | Market sales − Online sales |
                | **Diff Market vs Adjusted** | Market sales − Adjusted Market sales |
                | **Final Market sales** | For Outliers: Adjusted Market sales; For Normal: Market sales + (Total Diff for SKU × Region Market Share) |
                """)
            
            # ==========================================================================
            # SALES ALLOCATION TOOL TABLE
            # ==========================================================================
            st.divider()
            st.markdown("#### 📊 Sales Allocation Tool")
            
            # Build the sales allocation table
            # Market sales = Final Market sales from previous table
            # Product sales = Final product sales from previous table
            allocation_data = []
            for _, row in regions_df.iterrows():
                product_sales_final = row['Final product sales']
                market_sales_final = row['Final Market sales']
                ms_calc = (product_sales_final / market_sales_final * 100) if market_sales_final > 0 else 0
                
                allocation_data.append({
                    'Region': row['Region'],
                    'SKU': row['SKU'],
                    'Market sales': market_sales_final,
                    'Product sales': product_sales_final,
                    'MS': ms_calc
                })
            
            allocation_df = pd.DataFrame(allocation_data)
            allocation_df = allocation_df.sort_values(by=['SKU', 'Product sales'], ascending=[True, False])
            
            # Format for display
            allocation_formatted = allocation_df.copy()
            allocation_formatted['Market sales'] = allocation_formatted['Market sales'].apply(lambda x: f"{x:,.0f}")
            allocation_formatted['Product sales'] = allocation_formatted['Product sales'].apply(lambda x: f"{x:,.0f}")
            allocation_formatted['MS'] = allocation_formatted['MS'].apply(lambda x: f"{x:.2f}%")
            
            st.dataframe(allocation_formatted, use_container_width=True, hide_index=True)
            
            # Export Sales Allocation to Excel
            st.divider()
            
            buffer_allocation = io.BytesIO()
            with pd.ExcelWriter(buffer_allocation, engine='openpyxl') as writer:
                # Create a copy for Excel export with MS as decimal for percentage formatting
                excel_df = allocation_df.copy()
                excel_df['MS'] = excel_df['MS'] / 100  # Convert to decimal for Excel percentage format
                excel_df.to_excel(writer, sheet_name='Sales Allocation', index=False)
                
                # Format MS column as percentage in Excel
                worksheet = writer.sheets['Sales Allocation']
                from openpyxl.styles import numbers
                for row in range(2, len(excel_df) + 2):  # Start from row 2 (after header)
                    worksheet.cell(row=row, column=5).number_format = '0.00%'
            
            st.download_button(
                label="📥 Export Sales Allocation to Excel",
                data=buffer_allocation.getvalue(),
                file_name="portugal_sales_allocation.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="export_allocation"
            )
            
        else:
            st.info("No region data to display. Please analyze SKUs in the Outliers Detection tab first.")


# ============================================================================
# RUN APPLICATION
# ============================================================================
if __name__ == "__main__":
    main()
