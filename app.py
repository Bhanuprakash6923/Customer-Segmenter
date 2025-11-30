import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
from io import BytesIO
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
    .report-section {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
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

def feature_engineering(df):
    st.markdown("### 🔧 Feature Engineering")
    st.markdown("Create derived metrics from existing customer data to improve segmentation.")
    
    numeric_cols = get_numeric_columns(df)
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for feature engineering.")
        return df
    
    df_engineered = df.copy()
    
    st.markdown("#### Create Ratio Features")
    col1, col2 = st.columns(2)
    
    with col1:
        numerator = st.selectbox("Numerator:", numeric_cols, key="ratio_num")
    with col2:
        denominator = st.selectbox("Denominator:", numeric_cols, key="ratio_denom")
    
    ratio_name = st.text_input("Ratio feature name:", f"{numerator}_per_{denominator}")
    
    if st.button("Create Ratio Feature", key="create_ratio"):
        if denominator and numerator:
            df_engineered[ratio_name] = df_engineered[numerator] / df_engineered[denominator].replace(0, np.nan)
            df_engineered[ratio_name] = df_engineered[ratio_name].fillna(0)
            st.session_state['engineered_df'] = df_engineered
            st.success(f"Created feature: {ratio_name}")
    
    st.markdown("---")
    st.markdown("#### Create Binned Features")
    
    bin_col = st.selectbox("Column to bin:", numeric_cols, key="bin_col")
    n_bins = st.slider("Number of bins:", 2, 10, 4, key="n_bins")
    bin_name = st.text_input("Binned feature name:", f"{bin_col}_binned")
    
    if st.button("Create Binned Feature", key="create_bin"):
        df_to_use = st.session_state.get('engineered_df', df_engineered)
        df_to_use[bin_name] = pd.qcut(df_to_use[bin_col], q=n_bins, labels=[f"Q{i+1}" for i in range(n_bins)], duplicates='drop')
        st.session_state['engineered_df'] = df_to_use
        st.success(f"Created feature: {bin_name}")
    
    st.markdown("---")
    st.markdown("#### Create Interaction Features")
    
    col1, col2 = st.columns(2)
    with col1:
        interact1 = st.selectbox("First feature:", numeric_cols, key="interact1")
    with col2:
        interact2 = st.selectbox("Second feature:", numeric_cols, key="interact2")
    
    operation = st.selectbox("Operation:", ["Multiply", "Add", "Subtract"], key="operation")
    interact_name = st.text_input("Interaction feature name:", f"{interact1}_{operation.lower()}_{interact2}")
    
    if st.button("Create Interaction Feature", key="create_interact"):
        df_to_use = st.session_state.get('engineered_df', df_engineered)
        if operation == "Multiply":
            df_to_use[interact_name] = df_to_use[interact1] * df_to_use[interact2]
        elif operation == "Add":
            df_to_use[interact_name] = df_to_use[interact1] + df_to_use[interact2]
        else:
            df_to_use[interact_name] = df_to_use[interact1] - df_to_use[interact2]
        st.session_state['engineered_df'] = df_to_use
        st.success(f"Created feature: {interact_name}")
    
    st.markdown("---")
    st.markdown("#### Normalization / Standardization")
    
    norm_cols = st.multiselect("Columns to normalize:", numeric_cols, key="norm_cols")
    norm_method = st.radio("Method:", ["Min-Max Scaling", "Z-Score Standardization"], horizontal=True)
    
    if st.button("Apply Normalization", key="apply_norm"):
        df_to_use = st.session_state.get('engineered_df', df_engineered)
        for col in norm_cols:
            if norm_method == "Min-Max Scaling":
                min_val = df_to_use[col].min()
                max_val = df_to_use[col].max()
                df_to_use[f"{col}_normalized"] = (df_to_use[col] - min_val) / (max_val - min_val) if max_val > min_val else 0
            else:
                mean_val = df_to_use[col].mean()
                std_val = df_to_use[col].std()
                df_to_use[f"{col}_standardized"] = (df_to_use[col] - mean_val) / std_val if std_val > 0 else 0
        st.session_state['engineered_df'] = df_to_use
        st.success(f"Applied {norm_method} to {len(norm_cols)} columns")
    
    df_result = st.session_state.get('engineered_df', df_engineered)
    
    st.markdown("---")
    st.markdown("#### Current Dataset Preview")
    st.dataframe(df_result.head(10), use_container_width=True)
    
    new_cols = [c for c in df_result.columns if c not in df.columns]
    if new_cols:
        st.info(f"New features created: {', '.join(new_cols)}")
    
    return df_result

def perform_clustering(df):
    st.markdown("### 🎯 Multi-Algorithm Clustering")
    
    numeric_cols = get_numeric_columns(df)
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for clustering.")
        return None, None, None, None
    
    algorithm = st.selectbox(
        "Select Clustering Algorithm:",
        ["KMeans", "DBSCAN", "Hierarchical (Agglomerative)"],
        key="cluster_algo"
    )
    
    st.markdown("#### Select Features for Clustering")
    cluster_features = st.multiselect(
        "Choose features to use for segmentation:",
        numeric_cols,
        default=numeric_cols[:min(5, len(numeric_cols))],
        key="cluster_features_select"
    )
    
    if len(cluster_features) < 2:
        st.warning("Please select at least 2 features for clustering.")
        return None, None, None, None
    
    X = df[cluster_features].copy()
    
    if X.isnull().any().any():
        st.warning("Selected features contain missing values. Filling with median...")
        X = X.fillna(X.median())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if algorithm == "KMeans":
        return perform_kmeans_clustering(df, X_scaled, cluster_features)
    elif algorithm == "DBSCAN":
        return perform_dbscan_clustering(df, X_scaled, cluster_features)
    else:
        return perform_hierarchical_clustering(df, X_scaled, cluster_features)

def perform_kmeans_clustering(df, X_scaled, cluster_features):
    st.markdown("#### KMeans Configuration")
    
    st.markdown("##### Determine Optimal Number of Clusters")
    
    col1, col2 = st.columns(2)
    
    max_clusters = min(10, len(df) - 1)
    inertias = []
    silhouette_scores_list = []
    K_range = range(2, max_clusters + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouette_scores_list.append(silhouette_score(X_scaled, kmeans.labels_))
    
    with col1:
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(x=list(K_range), y=inertias,
                                        mode='lines+markers', name='Inertia'))
        fig_elbow.update_layout(title="Elbow Method",
                                xaxis_title="Number of Clusters",
                                yaxis_title="Inertia")
        st.plotly_chart(fig_elbow, use_container_width=True)
    
    with col2:
        fig_silhouette = go.Figure()
        fig_silhouette.add_trace(go.Scatter(x=list(K_range), y=silhouette_scores_list,
                                             mode='lines+markers', name='Silhouette Score',
                                             line=dict(color='green')))
        fig_silhouette.update_layout(title="Silhouette Score Analysis",
                                      xaxis_title="Number of Clusters",
                                      yaxis_title="Silhouette Score")
        st.plotly_chart(fig_silhouette, use_container_width=True)
    
    optimal_k = list(K_range)[np.argmax(silhouette_scores_list)]
    st.info(f"Suggested optimal number of clusters based on silhouette score: **{optimal_k}**")
    
    n_clusters = st.slider("Select number of clusters:", 2, max_clusters, optimal_k, key="kmeans_k")
    
    if st.button("Run KMeans Clustering", type="primary", key="run_kmeans"):
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        df_result = df.copy()
        df_result['Cluster'] = clusters
        
        sil_score = silhouette_score(X_scaled, clusters)
        ch_score = calinski_harabasz_score(X_scaled, clusters)
        db_score = davies_bouldin_score(X_scaled, clusters)
        
        st.session_state['clustered_df'] = df_result
        st.session_state['selected_features'] = cluster_features
        st.session_state['n_clusters'] = n_clusters
        st.session_state['X_scaled'] = X_scaled
        st.session_state['algorithm'] = 'KMeans'
        st.session_state['cluster_metrics'] = {
            'silhouette': sil_score,
            'calinski_harabasz': ch_score,
            'davies_bouldin': db_score
        }
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Silhouette Score", f"{sil_score:.3f}")
        with col2:
            st.metric("Calinski-Harabasz", f"{ch_score:.1f}")
        with col3:
            st.metric("Davies-Bouldin", f"{db_score:.3f}")
        
        st.success(f"KMeans clustering completed! Created {n_clusters} customer segments.")
        
        return df_result, cluster_features, n_clusters, 'KMeans'
    
    if 'clustered_df' in st.session_state and st.session_state.get('algorithm') == 'KMeans':
        return st.session_state['clustered_df'], st.session_state['selected_features'], st.session_state['n_clusters'], 'KMeans'
    
    return None, None, None, None

def perform_dbscan_clustering(df, X_scaled, cluster_features):
    st.markdown("#### DBSCAN Configuration")
    st.markdown("DBSCAN finds clusters of varying shapes and identifies outliers as noise points.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        eps = st.slider("Epsilon (neighborhood radius):", 0.1, 3.0, 0.5, 0.1, key="dbscan_eps")
    with col2:
        min_samples = st.slider("Minimum samples:", 2, 20, 5, key="dbscan_min")
    
    if st.button("Run DBSCAN Clustering", type="primary", key="run_dbscan"):
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(X_scaled)
        
        n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
        n_noise = list(clusters).count(-1)
        
        df_result = df.copy()
        df_result['Cluster'] = clusters
        
        if n_clusters > 1:
            mask = clusters != -1
            sil_score = silhouette_score(X_scaled[mask], clusters[mask]) if mask.sum() > 1 else 0
        else:
            sil_score = 0
        
        st.session_state['clustered_df'] = df_result
        st.session_state['selected_features'] = cluster_features
        st.session_state['n_clusters'] = n_clusters
        st.session_state['X_scaled'] = X_scaled
        st.session_state['algorithm'] = 'DBSCAN'
        st.session_state['cluster_metrics'] = {
            'silhouette': sil_score,
            'n_noise': n_noise
        }
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Clusters Found", n_clusters)
        with col2:
            st.metric("Noise Points", n_noise)
        with col3:
            st.metric("Silhouette Score", f"{sil_score:.3f}")
        
        if n_clusters == 0:
            st.warning("No clusters found. Try adjusting eps or min_samples parameters.")
        else:
            st.success(f"DBSCAN clustering completed! Found {n_clusters} clusters and {n_noise} noise points.")
        
        return df_result, cluster_features, n_clusters, 'DBSCAN'
    
    if 'clustered_df' in st.session_state and st.session_state.get('algorithm') == 'DBSCAN':
        return st.session_state['clustered_df'], st.session_state['selected_features'], st.session_state['n_clusters'], 'DBSCAN'
    
    return None, None, None, None

def perform_hierarchical_clustering(df, X_scaled, cluster_features):
    st.markdown("#### Hierarchical Clustering Configuration")
    st.markdown("Agglomerative clustering builds a hierarchy of clusters from bottom-up.")
    
    linkage_method = st.selectbox(
        "Linkage method:",
        ["ward", "complete", "average", "single"],
        key="hier_linkage"
    )
    
    st.markdown("##### Dendrogram Visualization")
    
    if len(df) <= 100:
        Z = linkage(X_scaled, method=linkage_method)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        dendrogram(Z, truncate_mode='level', p=5, ax=ax)
        ax.set_title(f"Hierarchical Clustering Dendrogram ({linkage_method} linkage)")
        ax.set_xlabel("Sample Index")
        ax.set_ylabel("Distance")
        st.pyplot(fig)
        plt.close()
    else:
        st.info("Dendrogram visualization is available for datasets with 100 or fewer samples.")
    
    max_clusters = min(10, len(df) - 1)
    n_clusters = st.slider("Select number of clusters:", 2, max_clusters, 3, key="hier_k")
    
    if st.button("Run Hierarchical Clustering", type="primary", key="run_hier"):
        agg_clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method)
        clusters = agg_clustering.fit_predict(X_scaled)
        
        df_result = df.copy()
        df_result['Cluster'] = clusters
        
        sil_score = silhouette_score(X_scaled, clusters)
        ch_score = calinski_harabasz_score(X_scaled, clusters)
        db_score = davies_bouldin_score(X_scaled, clusters)
        
        st.session_state['clustered_df'] = df_result
        st.session_state['selected_features'] = cluster_features
        st.session_state['n_clusters'] = n_clusters
        st.session_state['X_scaled'] = X_scaled
        st.session_state['algorithm'] = 'Hierarchical'
        st.session_state['cluster_metrics'] = {
            'silhouette': sil_score,
            'calinski_harabasz': ch_score,
            'davies_bouldin': db_score
        }
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Silhouette Score", f"{sil_score:.3f}")
        with col2:
            st.metric("Calinski-Harabasz", f"{ch_score:.1f}")
        with col3:
            st.metric("Davies-Bouldin", f"{db_score:.3f}")
        
        st.success(f"Hierarchical clustering completed! Created {n_clusters} customer segments.")
        
        return df_result, cluster_features, n_clusters, 'Hierarchical'
    
    if 'clustered_df' in st.session_state and st.session_state.get('algorithm') == 'Hierarchical':
        return st.session_state['clustered_df'], st.session_state['selected_features'], st.session_state['n_clusters'], 'Hierarchical'
    
    return None, None, None, None

def compare_algorithms(df):
    st.markdown("### 🔄 Algorithm Comparison")
    st.markdown("Compare different clustering algorithms side-by-side to find the best approach.")
    
    numeric_cols = get_numeric_columns(df)
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for clustering comparison.")
        return
    
    cluster_features = st.multiselect(
        "Select features for comparison:",
        numeric_cols,
        default=numeric_cols[:min(5, len(numeric_cols))],
        key="compare_features"
    )
    
    if len(cluster_features) < 2:
        st.warning("Please select at least 2 features.")
        return
    
    X = df[cluster_features].copy()
    if X.isnull().any().any():
        X = X.fillna(X.median())
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_clusters_compare = st.slider("Number of clusters (for KMeans & Hierarchical):", 2, 8, 4, key="n_compare")
    with col2:
        eps_compare = st.slider("DBSCAN epsilon:", 0.1, 3.0, 0.5, 0.1, key="eps_compare")
    
    if st.button("Run Comparison", type="primary", key="run_compare"):
        results = []
        
        kmeans = KMeans(n_clusters=n_clusters_compare, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(X_scaled)
        results.append({
            'Algorithm': 'KMeans',
            'Clusters': n_clusters_compare,
            'Silhouette': silhouette_score(X_scaled, kmeans_labels),
            'Calinski-Harabasz': calinski_harabasz_score(X_scaled, kmeans_labels),
            'Davies-Bouldin': davies_bouldin_score(X_scaled, kmeans_labels),
            'Labels': kmeans_labels
        })
        
        hier = AgglomerativeClustering(n_clusters=n_clusters_compare, linkage='ward')
        hier_labels = hier.fit_predict(X_scaled)
        results.append({
            'Algorithm': 'Hierarchical',
            'Clusters': n_clusters_compare,
            'Silhouette': silhouette_score(X_scaled, hier_labels),
            'Calinski-Harabasz': calinski_harabasz_score(X_scaled, hier_labels),
            'Davies-Bouldin': davies_bouldin_score(X_scaled, hier_labels),
            'Labels': hier_labels
        })
        
        dbscan = DBSCAN(eps=eps_compare, min_samples=5)
        dbscan_labels = dbscan.fit_predict(X_scaled)
        n_dbscan_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
        
        if n_dbscan_clusters > 1:
            mask = dbscan_labels != -1
            dbscan_sil = silhouette_score(X_scaled[mask], dbscan_labels[mask]) if mask.sum() > 1 else 0
            dbscan_ch = calinski_harabasz_score(X_scaled[mask], dbscan_labels[mask]) if mask.sum() > 1 else 0
            dbscan_db = davies_bouldin_score(X_scaled[mask], dbscan_labels[mask]) if mask.sum() > 1 else 0
        else:
            dbscan_sil, dbscan_ch, dbscan_db = 0, 0, 0
        
        results.append({
            'Algorithm': 'DBSCAN',
            'Clusters': n_dbscan_clusters,
            'Silhouette': dbscan_sil,
            'Calinski-Harabasz': dbscan_ch,
            'Davies-Bouldin': dbscan_db,
            'Labels': dbscan_labels
        })
        
        st.session_state['comparison_results'] = results
        st.session_state['comparison_X_scaled'] = X_scaled
        st.session_state['comparison_features'] = cluster_features
        
        comparison_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'Labels'} for r in results])
        
        st.markdown("#### Performance Metrics Comparison")
        st.dataframe(comparison_df.round(3), use_container_width=True)
        
        st.markdown("#### Visual Comparison")
        
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        fig = make_subplots(rows=1, cols=3,
                           subplot_titles=['KMeans', 'Hierarchical', 'DBSCAN'])
        
        colors = px.colors.qualitative.Set1
        
        for idx, result in enumerate(results):
            labels = result['Labels']
            unique_labels = sorted(set(labels))
            for label in unique_labels:
                mask = labels == label
                color_idx = label % len(colors) if label >= 0 else len(colors) - 1
                fig.add_trace(
                    go.Scatter(x=X_pca[mask, 0], y=X_pca[mask, 1],
                              mode='markers',
                              marker=dict(color=colors[color_idx], size=8),
                              name=f'Cluster {label}' if label >= 0 else 'Noise',
                              showlegend=(idx == 0)),
                    row=1, col=idx+1
                )
        
        fig.update_layout(height=400, title_text="Cluster Assignments by Algorithm (PCA View)")
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("#### Metrics Interpretation")
        st.markdown("""
        - **Silhouette Score** (higher is better, range -1 to 1): Measures how similar objects are to their own cluster vs other clusters
        - **Calinski-Harabasz Index** (higher is better): Ratio of between-cluster to within-cluster dispersion
        - **Davies-Bouldin Index** (lower is better): Average similarity between each cluster and its most similar cluster
        """)
        
        best_sil = comparison_df.loc[comparison_df['Silhouette'].idxmax(), 'Algorithm']
        st.success(f"Best algorithm by Silhouette Score: **{best_sil}**")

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
    
    viz_type = st.radio("Select visualization type:", ["2D Scatter", "3D Scatter"], horizontal=True, key="viz_type")
    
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
    
    selected_feature = st.selectbox("Select feature to analyze:", features, key="feature_dist")
    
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
    
    for cluster in sorted(df['Cluster'].unique()):
        if cluster == -1:
            continue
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
    
    for cluster in sorted(df['Cluster'].unique()):
        if cluster == -1:
            cluster_label = "Noise Points"
        else:
            cluster_label = f"Cluster {cluster}"
        
        with st.expander(f"{cluster_label} - {cluster_counts.get(cluster, 0)} customers ({cluster_counts.get(cluster, 0)/len(df)*100:.1f}%)"):
            cluster_data = df[df['Cluster'] == cluster]
            
            st.markdown("**Mean Values:**")
            means = cluster_data[features].mean().round(2)
            st.dataframe(means.to_frame().T, use_container_width=True)
            
            if cluster != -1:
                st.markdown("**Key Characteristics:**")
                high_features = normalized_means.loc[cluster][normalized_means.loc[cluster] > 20].index.tolist()
                low_features = normalized_means.loc[cluster][normalized_means.loc[cluster] < -20].index.tolist()
                
                if high_features:
                    st.success(f"High in: {', '.join(high_features)}")
                if low_features:
                    st.warning(f"Low in: {', '.join(low_features)}")
    
    st.markdown("#### Heatmap: Cluster Feature Comparison")
    
    valid_clusters = [c for c in sorted(df['Cluster'].unique()) if c != -1]
    if valid_clusters:
        fig_heatmap = px.imshow(
            normalized_means.loc[valid_clusters].T,
            labels=dict(x="Cluster", y="Feature", color="% Deviation"),
            x=[f"Cluster {i}" for i in valid_clusters],
            y=features,
            color_continuous_scale='RdBu_r',
            aspect='auto'
        )
        fig_heatmap.update_layout(title="Feature Values: % Deviation from Mean", height=400)
        st.plotly_chart(fig_heatmap, use_container_width=True)

def generate_report(df, features, n_clusters, algorithm):
    st.markdown("### 📄 Segmentation Report")
    st.markdown("Download a comprehensive report of your customer segmentation analysis.")
    
    cluster_counts = df['Cluster'].value_counts().sort_index()
    cluster_means = df.groupby('Cluster')[features].mean()
    overall_means = df[features].mean()
    normalized_means = (cluster_means - overall_means) / overall_means * 100
    
    metrics = st.session_state.get('cluster_metrics', {})
    
    report_content = f"""# Customer Segmentation Report
Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Executive Summary
- **Algorithm Used:** {algorithm}
- **Number of Segments:** {n_clusters}
- **Total Customers Analyzed:** {len(df):,}
- **Features Used:** {', '.join(features)}

## Clustering Quality Metrics
"""
    
    if 'silhouette' in metrics:
        report_content += f"- **Silhouette Score:** {metrics['silhouette']:.3f}\n"
    if 'calinski_harabasz' in metrics:
        report_content += f"- **Calinski-Harabasz Index:** {metrics['calinski_harabasz']:.1f}\n"
    if 'davies_bouldin' in metrics:
        report_content += f"- **Davies-Bouldin Index:** {metrics['davies_bouldin']:.3f}\n"
    if 'n_noise' in metrics:
        report_content += f"- **Noise Points:** {metrics['n_noise']}\n"
    
    report_content += "\n## Segment Overview\n\n"
    report_content += "| Segment | Size | Percentage |\n"
    report_content += "|---------|------|------------|\n"
    
    for cluster in sorted(df['Cluster'].unique()):
        count = cluster_counts.get(cluster, 0)
        pct = count / len(df) * 100
        label = "Noise" if cluster == -1 else f"Cluster {cluster}"
        report_content += f"| {label} | {count:,} | {pct:.1f}% |\n"
    
    report_content += "\n## Segment Profiles\n\n"
    
    for cluster in sorted(df['Cluster'].unique()):
        if cluster == -1:
            continue
        
        cluster_data = df[df['Cluster'] == cluster]
        report_content += f"### Cluster {cluster}\n"
        report_content += f"- **Size:** {len(cluster_data):,} customers ({len(cluster_data)/len(df)*100:.1f}%)\n\n"
        
        report_content += "**Key Characteristics:**\n"
        high_features = normalized_means.loc[cluster][normalized_means.loc[cluster] > 20].index.tolist()
        low_features = normalized_means.loc[cluster][normalized_means.loc[cluster] < -20].index.tolist()
        
        if high_features:
            report_content += f"- High in: {', '.join(high_features)}\n"
        if low_features:
            report_content += f"- Low in: {', '.join(low_features)}\n"
        
        report_content += "\n**Mean Values:**\n\n"
        report_content += "| Feature | Value | vs Overall |\n"
        report_content += "|---------|-------|------------|\n"
        
        for feature in features:
            mean_val = cluster_means.loc[cluster, feature]
            deviation = normalized_means.loc[cluster, feature]
            direction = "↑" if deviation > 0 else "↓" if deviation < 0 else "→"
            report_content += f"| {feature} | {mean_val:.2f} | {direction} {abs(deviation):.1f}% |\n"
        
        report_content += "\n"
    
    report_content += """## Recommendations

Based on the segmentation analysis:

1. **Target Marketing:** Develop targeted campaigns for each segment based on their unique characteristics
2. **Resource Allocation:** Allocate resources proportionally to segment sizes and values
3. **Product Development:** Consider segment-specific product offerings or features
4. **Customer Retention:** Identify at-risk segments and develop retention strategies
5. **Cross-selling:** Look for opportunities to move customers between segments

## Methodology Notes

- Features were standardized (z-score) before clustering
- PCA was used for visualization purposes
- Silhouette score was used to evaluate cluster quality

---
*Report generated by Customer Segmentation Analysis Tool*
"""
    
    st.download_button(
        label="Download Report (Markdown)",
        data=report_content,
        file_name="segmentation_report.md",
        mime="text/markdown"
    )
    
    csv_data = df.to_csv(index=False)
    st.download_button(
        label="Download Segmented Data (CSV)",
        data=csv_data,
        file_name="segmented_customers.csv",
        mime="text/csv"
    )
    
    summary_data = pd.DataFrame({
        'Cluster': sorted(df['Cluster'].unique()),
        'Size': [cluster_counts.get(c, 0) for c in sorted(df['Cluster'].unique())],
        'Percentage': [cluster_counts.get(c, 0)/len(df)*100 for c in sorted(df['Cluster'].unique())]
    })
    for feature in features:
        summary_data[f'{feature}_mean'] = [cluster_means.loc[c, feature] if c in cluster_means.index else 0 for c in sorted(df['Cluster'].unique())]
    
    summary_csv = summary_data.to_csv(index=False)
    st.download_button(
        label="Download Cluster Summary (CSV)",
        data=summary_csv,
        file_name="cluster_summary.csv",
        mime="text/csv"
    )
    
    st.markdown("---")
    st.markdown("#### Report Preview")
    st.markdown(report_content)

def explore_segments(df, features):
    st.markdown("### 🔍 Segment Explorer")
    
    selected_cluster = st.selectbox(
        "Select a segment to explore:",
        sorted(df['Cluster'].unique()),
        format_func=lambda x: "Noise Points" if x == -1 else f"Cluster {x}"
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
    st.markdown('<p class="sub-header">Advanced customer segmentation with multiple algorithms</p>', unsafe_allow_html=True)
    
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
        df_to_use = st.session_state.get('engineered_df', df)
        
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
            "📈 EDA Overview",
            "📊 Distributions",
            "🔗 Correlations",
            "🔧 Feature Engineering",
            "🎯 Clustering",
            "🔄 Compare Algorithms",
            "🔍 Segment Explorer",
            "📄 Reports"
        ])
        
        with tab1:
            perform_eda(df_to_use)
        
        with tab2:
            visualize_distributions(df_to_use)
        
        with tab3:
            visualize_correlations(df_to_use)
        
        with tab4:
            df_engineered = feature_engineering(df_to_use)
            if 'engineered_df' in st.session_state:
                df_to_use = st.session_state['engineered_df']
        
        with tab5:
            df_for_clustering = st.session_state.get('engineered_df', df)
            clustered_df, cluster_features, n_clusters, algorithm = perform_clustering(df_for_clustering)
            
            if clustered_df is not None:
                st.markdown("---")
                visualize_clusters(clustered_df, cluster_features, n_clusters)
                st.markdown("---")
                analyze_cluster_profiles(clustered_df, cluster_features, n_clusters)
        
        with tab6:
            df_for_compare = st.session_state.get('engineered_df', df)
            compare_algorithms(df_for_compare)
        
        with tab7:
            if 'clustered_df' in st.session_state:
                explore_segments(
                    st.session_state['clustered_df'],
                    st.session_state['selected_features']
                )
            else:
                st.info("Please run clustering first in the 'Clustering' tab to explore segments.")
        
        with tab8:
            if 'clustered_df' in st.session_state:
                generate_report(
                    st.session_state['clustered_df'],
                    st.session_state['selected_features'],
                    st.session_state['n_clusters'],
                    st.session_state.get('algorithm', 'KMeans')
                )
            else:
                st.info("Please run clustering first in the 'Clustering' tab to generate reports.")
    else:
        st.markdown("""
        ### Welcome to Customer Segmentation Analysis!
        
        This application helps you:
        - **Explore** your customer data with comprehensive EDA
        - **Engineer** new features from existing data
        - **Segment** customers using multiple algorithms (KMeans, DBSCAN, Hierarchical)
        - **Compare** different clustering approaches side-by-side
        - **Analyze** cluster profiles and characteristics
        - **Generate** downloadable reports with insights
        - **Export** segmented data for further use
        
        👈 **Get started by selecting a data source in the sidebar!**
        """)

if __name__ == "__main__":
    main()
