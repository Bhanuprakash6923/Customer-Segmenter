import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data():
    return pd.read_csv("data/sample_customers.csv")

def load_uploaded_data(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def get_numeric_columns(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()

def get_categorical_columns(df):
    return df.select_dtypes(include=['object', 'category']).columns.tolist()

def perform_eda(df):
    st.markdown("### 📈 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Rows", f"{df.shape[0]:,}")
    with col2:
        st.metric("Total Columns", f"{df.shape[1]:,}")
    with col3:
        st.metric("Numeric Columns", len(get_numeric_columns(df)))
    with col4:
        st.metric("Categorical Columns", len(get_categorical_columns(df)))
    
    st.markdown("### 📋 Data Preview")
    st.dataframe(df.head(20), use_container_width=True)
    
    st.markdown("### 📊 Statistical Summary")
    numeric_cols = get_numeric_columns(df)
    if numeric_cols:
        stats_df = df[numeric_cols].describe().T
        stats_df['missing'] = df[numeric_cols].isnull().sum()
        stats_df['missing_pct'] = (df[numeric_cols].isnull().sum() / len(df) * 100).round(2)
        st.dataframe(stats_df, use_container_width=True)
    
    st.markdown("### 🔍 Missing Values Analysis")
    missing_data = pd.DataFrame({
        'Column': df.columns,
        'Missing Count': df.isnull().sum().values,
        'Missing Percentage': (df.isnull().sum().values / len(df) * 100).round(2)
    })
    missing_data = missing_data[missing_data['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
    
    if len(missing_data) > 0:
        fig = px.bar(missing_data, x='Column', y='Missing Percentage',
                     title='Missing Values by Column',
                     color='Missing Percentage',
                     color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values found in the dataset!")

def visualize_distributions(df):
    st.markdown("### 📊 Distribution Analysis")
    
    numeric_cols = get_numeric_columns(df)
    
    if not numeric_cols:
        st.warning("No numeric columns found for distribution analysis.")
        return
    
    selected_cols = st.multiselect(
        "Select columns for distribution plots:",
        numeric_cols,
        default=numeric_cols[:min(4, len(numeric_cols))]
    )
    
    if selected_cols:
        n_cols = min(2, len(selected_cols))
        n_rows = (len(selected_cols) + n_cols - 1) // n_cols
        
        fig = make_subplots(rows=n_rows, cols=n_cols,
                           subplot_titles=selected_cols)
        
        for idx, col in enumerate(selected_cols):
            row = idx // n_cols + 1
            col_idx = idx % n_cols + 1
            
            fig.add_trace(
                go.Histogram(x=df[col], name=col, showlegend=False),
                row=row, col=col_idx
            )
        
        fig.update_layout(height=300 * n_rows, title_text="Distribution of Selected Features")
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 📦 Box Plots")
    box_cols = st.multiselect(
        "Select columns for box plots:",
        numeric_cols,
        default=numeric_cols[:min(4, len(numeric_cols))],
        key="box_cols"
    )
    
    if box_cols:
        fig = go.Figure()
        for col in box_cols:
            fig.add_trace(go.Box(y=df[col], name=col))
        fig.update_layout(title="Box Plots of Selected Features", height=500)
        st.plotly_chart(fig, use_container_width=True)

def visualize_correlations(df):
    st.markdown("### 🔗 Correlation Analysis")
    
    numeric_cols = get_numeric_columns(df)
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for correlation analysis.")
        return
    
    corr_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(corr_matrix,
                    labels=dict(color="Correlation"),
                    x=numeric_cols,
                    y=numeric_cols,
                    color_continuous_scale='RdBu_r',
                    aspect='auto')
    fig.update_layout(title="Correlation Heatmap", height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("### 📈 Scatter Plot Matrix")
    scatter_cols = st.multiselect(
        "Select columns for scatter matrix (max 5):",
        numeric_cols,
        default=numeric_cols[:min(4, len(numeric_cols))],
        key="scatter_cols"
    )
    
    if len(scatter_cols) >= 2:
        scatter_cols = scatter_cols[:5]
        cat_cols = get_categorical_columns(df)
        color_col = None
        if cat_cols:
            color_col = st.selectbox("Color by (optional):", [None] + cat_cols)
        
        fig = px.scatter_matrix(df, dimensions=scatter_cols, color=color_col if color_col else None)
        fig.update_layout(height=700, title="Scatter Plot Matrix")
        st.plotly_chart(fig, use_container_width=True)

def perform_clustering(df):
    st.markdown("### 🎯 KMeans Clustering")
    
    numeric_cols = get_numeric_columns(df)
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for clustering.")
        return None, None, None
    
    st.markdown("#### Select Features for Clustering")
    cluster_features = st.multiselect(
        "Choose features to use for segmentation:",
        numeric_cols,
        default=numeric_cols[:min(5, len(numeric_cols))]
    )
    
    if len(cluster_features) < 2:
        st.warning("Please select at least 2 features for clustering.")
        return None, None, None
    
    X = df[cluster_features].copy()
    
    if X.isnull().any().any():
        st.warning("Selected features contain missing values. Filling with median...")
        X = X.fillna(X.median())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    st.markdown("#### Determine Optimal Number of Clusters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_clusters = min(10, len(df) - 1)
        inertias = []
        silhouette_scores = []
        K_range = range(2, max_clusters + 1)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X_scaled)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))
        
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(x=list(K_range), y=inertias,
                                        mode='lines+markers', name='Inertia'))
        fig_elbow.update_layout(title="Elbow Method",
                                xaxis_title="Number of Clusters",
                                yaxis_title="Inertia")
        st.plotly_chart(fig_elbow, use_container_width=True)
    
    with col2:
        fig_silhouette = go.Figure()
        fig_silhouette.add_trace(go.Scatter(x=list(K_range), y=silhouette_scores,
                                             mode='lines+markers', name='Silhouette Score',
                                             line=dict(color='green')))
        fig_silhouette.update_layout(title="Silhouette Score Analysis",
                                      xaxis_title="Number of Clusters",
                                      yaxis_title="Silhouette Score")
        st.plotly_chart(fig_silhouette, use_container_width=True)
    
    optimal_k = K_range[np.argmax(silhouette_scores)]
    st.info(f"Suggested optimal number of clusters based on silhouette score: **{optimal_k}**")
    
    n_clusters = st.slider("Select number of clusters:", 2, max_clusters, optimal_k)
    
    if st.button("Run Clustering", type="primary"):
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        df_result = df.copy()
        df_result['Cluster'] = clusters
        
        st.session_state['clustered_df'] = df_result
        st.session_state['cluster_features'] = cluster_features
        st.session_state['n_clusters'] = n_clusters
        st.session_state['X_scaled'] = X_scaled
        st.session_state['kmeans'] = kmeans
        
        st.success(f"Clustering completed! Created {n_clusters} customer segments.")
        
        return df_result, cluster_features, n_clusters
    
    if 'clustered_df' in st.session_state:
        return st.session_state['clustered_df'], st.session_state['cluster_features'], st.session_state['n_clusters']
    
    return None, None, None

def visualize_clusters(df, features, n_clusters):
    st.markdown("### 🎨 Cluster Visualization")
    
    X = df[features].copy()
    if X.isnull().any().any():
        X = X.fillna(X.median())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=min(3, len(features)))
    X_pca = pca.fit_transform(X_scaled)
    
    explained_var = pca.explained_variance_ratio_
    
    st.markdown("#### PCA Explained Variance")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("PC1 Variance", f"{explained_var[0]*100:.1f}%")
    with col2:
        if len(explained_var) > 1:
            st.metric("PC2 Variance", f"{explained_var[1]*100:.1f}%")
    with col3:
        if len(explained_var) > 2:
            st.metric("PC3 Variance", f"{explained_var[2]*100:.1f}%")
    
    viz_type = st.radio("Select visualization type:", ["2D Scatter", "3D Scatter"], horizontal=True)
    
    if viz_type == "2D Scatter":
        fig = px.scatter(
            x=X_pca[:, 0],
            y=X_pca[:, 1],
            color=df['Cluster'].astype(str),
            title="Customer Segments (PCA 2D View)",
            labels={'x': 'Principal Component 1', 'y': 'Principal Component 2', 'color': 'Cluster'},
            color_discrete_sequence=px.colors.qualitative.Set1
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    else:
        if X_pca.shape[1] >= 3:
            fig = px.scatter_3d(
                x=X_pca[:, 0],
                y=X_pca[:, 1],
                z=X_pca[:, 2],
                color=df['Cluster'].astype(str),
                title="Customer Segments (PCA 3D View)",
                labels={'x': 'PC1', 'y': 'PC2', 'z': 'PC3', 'color': 'Cluster'},
                color_discrete_sequence=px.colors.qualitative.Set1
            )
            fig.update_layout(height=700)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Need at least 3 features for 3D visualization.")
    
    st.markdown("#### Feature Distribution by Cluster")
    
    selected_feature = st.selectbox("Select feature to analyze:", features)
    
    fig = px.box(df, x='Cluster', y=selected_feature, color='Cluster',
                 title=f"Distribution of {selected_feature} by Cluster",
                 color_discrete_sequence=px.colors.qualitative.Set1)
    st.plotly_chart(fig, use_container_width=True)
    
    fig_violin = px.violin(df, x='Cluster', y=selected_feature, color='Cluster',
                           box=True, title=f"Violin Plot: {selected_feature} by Cluster",
                           color_discrete_sequence=px.colors.qualitative.Set1)
    st.plotly_chart(fig_violin, use_container_width=True)

def analyze_cluster_profiles(df, features, n_clusters):
    st.markdown("### 📊 Cluster Profile Analysis")
    
    cluster_summary = df.groupby('Cluster')[features].agg(['mean', 'median', 'std']).round(2)
    
    cluster_counts = df['Cluster'].value_counts().sort_index()
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### Cluster Sizes")
        fig_pie = px.pie(values=cluster_counts.values,
                         names=[f"Cluster {i}" for i in cluster_counts.index],
                         title="Customer Distribution by Segment",
                         color_discrete_sequence=px.colors.qualitative.Set1)
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        st.markdown("#### Cluster Size Details")
        size_df = pd.DataFrame({
            'Cluster': cluster_counts.index,
            'Count': cluster_counts.values,
            'Percentage': (cluster_counts.values / len(df) * 100).round(2)
        })
        st.dataframe(size_df, use_container_width=True)
    
    st.markdown("#### Cluster Characteristics (Mean Values)")
    
    cluster_means = df.groupby('Cluster')[features].mean()
    
    overall_means = df[features].mean()
    normalized_means = (cluster_means - overall_means) / overall_means * 100
    
    fig_radar = go.Figure()
    
    for cluster in range(n_clusters):
        values = normalized_means.loc[cluster].values.tolist()
        values.append(values[0])
        
        fig_radar.add_trace(go.Scatterpolar(
            r=values,
            theta=features + [features[0]],
            fill='toself',
            name=f'Cluster {cluster}'
        ))
    
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True)),
        showlegend=True,
        title="Cluster Profiles: % Deviation from Overall Mean",
        height=500
    )
    st.plotly_chart(fig_radar, use_container_width=True)
    
    st.markdown("#### Detailed Cluster Statistics")
    
    for cluster in range(n_clusters):
        with st.expander(f"Cluster {cluster} - {cluster_counts[cluster]} customers ({cluster_counts[cluster]/len(df)*100:.1f}%)"):
            cluster_data = df[df['Cluster'] == cluster]
            
            st.markdown("**Mean Values:**")
            means = cluster_data[features].mean().round(2)
            st.dataframe(means.to_frame().T, use_container_width=True)
            
            st.markdown("**Key Characteristics:**")
            high_features = normalized_means.loc[cluster][normalized_means.loc[cluster] > 20].index.tolist()
            low_features = normalized_means.loc[cluster][normalized_means.loc[cluster] < -20].index.tolist()
            
            if high_features:
                st.success(f"High in: {', '.join(high_features)}")
            if low_features:
                st.warning(f"Low in: {', '.join(low_features)}")
    
    st.markdown("#### Heatmap: Cluster Feature Comparison")
    
    fig_heatmap = px.imshow(
        normalized_means.T,
        labels=dict(x="Cluster", y="Feature", color="% Deviation"),
        x=[f"Cluster {i}" for i in range(n_clusters)],
        y=features,
        color_continuous_scale='RdBu_r',
        aspect='auto'
    )
    fig_heatmap.update_layout(title="Feature Values: % Deviation from Mean", height=400)
    st.plotly_chart(fig_heatmap, use_container_width=True)

def explore_segments(df, features):
    st.markdown("### 🔍 Segment Explorer")
    
    selected_cluster = st.selectbox(
        "Select a segment to explore:",
        sorted(df['Cluster'].unique()),
        format_func=lambda x: f"Cluster {x}"
    )
    
    cluster_data = df[df['Cluster'] == selected_cluster]
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Customers in Segment", len(cluster_data))
    with col2:
        st.metric("% of Total", f"{len(cluster_data)/len(df)*100:.1f}%")
    with col3:
        numeric_cols = get_numeric_columns(df)
        if 'Annual_Income' in numeric_cols:
            st.metric("Avg Income", f"${cluster_data['Annual_Income'].mean():,.0f}")
        elif numeric_cols:
            first_col = numeric_cols[0]
            st.metric(f"Avg {first_col}", f"{cluster_data[first_col].mean():,.2f}")
    
    st.markdown("#### Segment Statistics")
    stats = cluster_data[features].describe().round(2)
    st.dataframe(stats, use_container_width=True)
    
    st.markdown("#### Filter Segment Data")
    
    filter_cols = st.columns(3)
    filtered_data = cluster_data.copy()
    
    for idx, feature in enumerate(features[:3]):
        with filter_cols[idx]:
            min_val = float(cluster_data[feature].min())
            max_val = float(cluster_data[feature].max())
            if min_val < max_val:
                range_val = st.slider(
                    f"{feature}",
                    min_val, max_val,
                    (min_val, max_val),
                    key=f"filter_{feature}"
                )
                filtered_data = filtered_data[
                    (filtered_data[feature] >= range_val[0]) &
                    (filtered_data[feature] <= range_val[1])
                ]
    
    st.markdown(f"#### Filtered Results ({len(filtered_data)} customers)")
    st.dataframe(filtered_data, use_container_width=True)
    
    csv = filtered_data.to_csv(index=False)
    st.download_button(
        label="Download Segment Data",
        data=csv,
        file_name=f"cluster_{selected_cluster}_data.csv",
        mime="text/csv"
    )

def main():
    st.markdown('<p class="main-header">Customer Segmentation Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Analyze customer data using EDA and KMeans clustering</p>', unsafe_allow_html=True)
    
    with st.sidebar:
        st.markdown("## 📂 Data Source")
        data_source = st.radio(
            "Choose data source:",
            ["Use Sample Data", "Upload CSV File"]
        )
        
        if data_source == "Use Sample Data":
            df = load_sample_data()
            st.success("Sample data loaded!")
        else:
            uploaded_file = st.file_uploader("Upload your CSV file", type=['csv'])
            if uploaded_file is not None:
                df = load_uploaded_data(uploaded_file)
                if df is not None:
                    st.success("File uploaded successfully!")
            else:
                st.info("Please upload a CSV file to continue.")
                df = None
        
        if df is not None:
            st.markdown("---")
            st.markdown("## 📊 Quick Stats")
            st.write(f"**Rows:** {len(df):,}")
            st.write(f"**Columns:** {len(df.columns)}")
    
    if df is not None:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 EDA Overview",
            "📊 Distributions",
            "🔗 Correlations",
            "🎯 Clustering",
            "🔍 Segment Explorer"
        ])
        
        with tab1:
            perform_eda(df)
        
        with tab2:
            visualize_distributions(df)
        
        with tab3:
            visualize_correlations(df)
        
        with tab4:
            clustered_df, cluster_features, n_clusters = perform_clustering(df)
            
            if clustered_df is not None:
                st.markdown("---")
                visualize_clusters(clustered_df, cluster_features, n_clusters)
                st.markdown("---")
                analyze_cluster_profiles(clustered_df, cluster_features, n_clusters)
        
        with tab5:
            if 'clustered_df' in st.session_state:
                explore_segments(
                    st.session_state['clustered_df'],
                    st.session_state['cluster_features']
                )
            else:
                st.info("Please run clustering first in the 'Clustering' tab to explore segments.")
    else:
        st.markdown("""
        ### Welcome to Customer Segmentation Analysis!
        
        This application helps you:
        - **Explore** your customer data with comprehensive EDA
        - **Visualize** distributions and correlations
        - **Segment** customers using KMeans clustering
        - **Analyze** cluster profiles and characteristics
        - **Export** segmented data for further use
        
        👈 **Get started by selecting a data source in the sidebar!**
        """)

if __name__ == "__main__":
    main()
