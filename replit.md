# Customer Segmentation Analysis

## Overview
A comprehensive Python application for customer segmentation using Pandas, Exploratory Data Analysis (EDA), and multiple clustering algorithms. Built with Streamlit for an interactive web interface.

## Project Structure
```
├── app.py                      # Main Streamlit application
├── data/
│   └── sample_customers.csv    # Sample customer dataset (150 records)
├── .streamlit/
│   └── config.toml             # Streamlit server configuration
├── pyproject.toml              # Python dependencies
└── replit.md                   # Project documentation
```

## Features

### 1. Data Loading
- Upload custom CSV files for analysis
- Built-in sample customer dataset with 150 records
- Supports various customer attributes including demographics and purchase behavior

### 2. Exploratory Data Analysis (EDA)
- Dataset overview with row/column counts
- Data preview with first 20 records
- Statistical summary for numeric columns
- Missing values analysis with visualization

### 3. Distribution Analysis
- Interactive histograms for numeric features
- Box plots for outlier detection
- Configurable feature selection

### 4. Correlation Analysis
- Correlation heatmap for all numeric features
- Scatter plot matrix with optional color coding
- Feature relationship exploration

### 5. Feature Engineering
- Ratio feature creation (divide two columns)
- Binned feature creation (quartile-based)
- Interaction features (multiply, add, subtract)
- Normalization (Min-Max scaling) and Standardization (Z-score)

### 6. Multi-Algorithm Clustering
- **KMeans**: Classic centroid-based clustering with elbow method and silhouette analysis
- **DBSCAN**: Density-based clustering with configurable epsilon and min_samples
- **Hierarchical (Agglomerative)**: Bottom-up clustering with dendrogram visualization
- Configurable number of clusters (2-10)
- PCA-based 2D and 3D cluster visualization
- Quality metrics: Silhouette Score, Calinski-Harabasz Index, Davies-Bouldin Index

### 7. Algorithm Comparison
- Side-by-side comparison of KMeans, DBSCAN, and Hierarchical clustering
- Performance metrics comparison table
- Visual comparison with PCA-projected scatter plots
- Automatic best algorithm recommendation based on silhouette score

### 8. Cluster Profile Analysis
- Cluster size distribution (pie chart)
- Radar chart showing % deviation from overall mean
- Detailed cluster statistics
- Feature comparison heatmap

### 9. Segment Explorer
- Interactive segment filtering
- Detailed segment statistics
- Data export functionality (CSV download)

### 10. Downloadable Reports
- Markdown report with executive summary, methodology, and recommendations
- Segmented customer data (CSV)
- Cluster summary statistics (CSV)

## Sample Dataset Columns
- CustomerID: Unique identifier
- Age: Customer age
- Gender: Male/Female
- Annual_Income: Annual income in dollars
- Spending_Score: Purchase behavior score (1-100)
- Years_Customer: Customer tenure
- Purchase_Frequency: Number of purchases per period
- Avg_Transaction_Value: Average purchase amount
- Total_Purchases: Total amount spent
- Last_Purchase_Days: Days since last purchase
- Product_Category_Preference: Preferred product category

## Technology Stack
- **Frontend**: Streamlit
- **Data Processing**: Pandas, NumPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Machine Learning**: Scikit-learn (KMeans, DBSCAN, AgglomerativeClustering, PCA, StandardScaler)
- **Statistics**: SciPy

## Running the Application
The application runs on port 5000:
```bash
streamlit run app.py --server.port 5000
```

## Session State Keys
- `clustered_df`: DataFrame with cluster assignments
- `selected_features`: Features used for clustering
- `n_clusters`: Number of clusters
- `algorithm`: Current algorithm name (KMeans, DBSCAN, Hierarchical)
- `cluster_metrics`: Performance metrics dictionary
- `engineered_df`: DataFrame with engineered features
- `comparison_results`: Algorithm comparison results

## Recent Changes
- 2025-11-30: Added DBSCAN and Hierarchical clustering algorithms
- 2025-11-30: Added feature engineering tab with ratio, binned, interaction, and normalization features
- 2025-11-30: Added algorithm comparison with side-by-side visualization
- 2025-11-30: Added downloadable segmentation reports (Markdown, CSV)
- 2025-11-30: Initial release with full EDA and KMeans clustering
