#!/usr/bin/env python3
"""
Unified Data Platform — Production (Automation EDA Scenarios)
Save as app.py and run with: streamlit run app.py
"""

from __future__ import annotations
import streamlit as st
st.set_page_config(layout="wide", page_title="EarthMinds  Data Platform")
import pandas as pd
import numpy as np
import io, os, sys, json, tempfile, sqlite3, logging, yaml
import datetime as dt
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

# ---------- Optional imports (deferred/local imports inside functions where possible) ----------
# Plotly
try:
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.figure_factory as ff
    _has_plotly = True
except Exception:
    px = None
    _has_plotly = False

# Bokeh version detection & streamlit-bokeh
try:
    import bokeh
    BOKEH_VERSION = getattr(bokeh, "__version__", None)
except Exception:
    bokeh = None
    BOKEH_VERSION = None

try:
    from streamlit_bokeh import streamlit_bokeh
    _has_streamlit_bokeh = True
except Exception:
    streamlit_bokeh = None
    _has_streamlit_bokeh = False

# Holoviews / HVPlot
try:
    import holoviews as hv
    import hvplot.pandas  # registers hvplot
    hv.extension("bokeh")
    _has_hv = True
except Exception:
    hv = None
    _has_hv = False

# Datashader (deferred usage)
try:
    import datashader as ds
    _has_datashader = True
except Exception:
    ds = None
    _has_datashader = False

# Panel
try:
    import panel as pn
    pn.extension()
    _has_panel = True
except Exception:
    pn = None
    _has_panel = False

# PDF libs
try:
    import pdfplumber
    _has_pdfplumber = True
except Exception:
    pdfplumber = None
    _has_pdfplumber = False

try:
    import camelot
    _has_camelot = True
except Exception:
    camelot = None
    _has_camelot = False

try:
    import tabula
    _has_tabula = True
except Exception:
    tabula = None
    _has_tabula = False

# Pandera
try:
    import pandera as pa
    from pandera import DataFrameSchema, Column, Check
    _has_pandera = True
except Exception:
    pa = None
    _has_pandera = False

# ReportLab
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    _has_reportlab = True
except Exception:
    canvas = None
    ImageReader = None
    _has_reportlab = False

# WordCloud
try:
    from wordcloud import WordCloud
    _has_wordcloud = True
except Exception:
    WordCloud = None
    _has_wordcloud = False

# Statsmodels for decomposition
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    _has_statsmodels = True
except Exception:
    seasonal_decompose = None
    _has_statsmodels = False

# sklearn extras
try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.metrics import silhouette_score
    _has_sklearn = True
except Exception:
    PCA = None
    IsolationForest = None
    StandardScaler = None
    _has_sklearn = False

# sklearn imputer
try:
    from sklearn.impute import SimpleImputer
    _has_imputer = True
except Exception:
    SimpleImputer = None
    _has_imputer = False

# boto3
try:
    import boto3
    _has_boto3 = True
except Exception:
    boto3 = None
    _has_boto3 = False

# matplotlib for fallback image generation
try:
    import matplotlib.pyplot as plt
    _has_matplotlib = True
except Exception:
    plt = None
    _has_matplotlib = False

# seaborn for nicer default plots
try:
    import seaborn as sns
    _has_seaborn = True
except Exception:
    sns = None
    _has_seaborn = False

# Network analysis
try:
    import networkx as nx
    _has_networkx = True
except Exception:
    nx = None
    _has_networkx = False

# Geospatial
try:
    import geopandas as gpd
    import folium
    from streamlit_folium import folium_static
    _has_geopandas = True
except Exception:
    gpd = None
    _has_geopandas = False

# Text processing
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    from textblob import TextBlob
    _has_nltk = True
except Exception:
    nltk = None
    _has_nltk = False

# UMAP
try:
    import umap
    _has_umap = True
except Exception:
    umap = None
    _has_umap = False

# Text processing
try:
    from collections import Counter
    import re
    _has_counter = True
except Exception:
    Counter = None
    _has_counter = False

# ---------- Logging ----------
LOG_DIR = Path(".logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "streamlit_data_platform.log"
logger = logging.getLogger("streamlit_data_platform_prod_patched")
logger.setLevel(os.getenv("STREAMLIT_APP_LOGLEVEL", "INFO"))
if not logger.handlers:
    fh = logging.FileHandler(str(LOG_FILE))
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

def tail_log(n=200):
    try:
        with open(LOG_FILE, "rb") as f:
            f.seek(0, 2)
            length = f.tell()
            size = 8192
            data = b""
            while length > 0 and len(data) < n * 200:
                to_read = min(size, length)
                f.seek(length - to_read)
                block = f.read(to_read)
                data = block + data
                length -= to_read
            text = data.decode(errors="ignore")
        return "\n".join(text.splitlines()[-n:])
    except FileNotFoundError:
        return "Log file not created yet."

# ---------- Domain schemas ----------
DOMAIN_SCHEMAS = {
    "generic": {},
    "healthcare": {
        "patient_id": {"type": "categorical", "required": True},
        "admission_date": {"type": "date", "required": True},
        "discharge_date": {"type": "date"},
        "age": {"type": "numeric", "min": 0, "max": 130},
        "gender": {"type": "categorical"},
        "diagnosis_code": {"type": "categorical"},
        "charge_amount": {"type": "numeric", "min": 0}
    },
    "banking": {
        "account_id": {"type": "categorical", "required": True},
        "transaction_date": {"type": "date", "required": True},
        "transaction_amount": {"type": "numeric"},
        "balance": {"type": "numeric"},
        "merchant": {"type": "categorical"}
    },
    "logistics": {
        "shipment_id": {"type": "categorical", "required": True},
        "pickup_date": {"type": "date"},
        "delivery_date": {"type": "date"},
        "weight_kg": {"type": "numeric", "min": 0},
        "origin": {"type": "categorical"},
        "destination": {"type": "categorical"},
        "status": {"type": "categorical"}
    }
}

# ---------- Enhanced EDA Functions ----------
def detect_data_types(df: pd.DataFrame) -> Dict[str, str]:
    """Detect data types for each column"""
    type_mapping = {}
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            if df[col].nunique() < 10 and df[col].max() < 100:
                type_mapping[col] = 'categorical_numeric'
            else:
                type_mapping[col] = 'numeric'
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            type_mapping[col] = 'datetime'
        elif pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]):
            # Check if it's likely text or categorical
            unique_ratio = df[col].nunique() / len(df[col])
            if unique_ratio < 0.05 or df[col].nunique() < 20:
                type_mapping[col] = 'categorical'
            else:
                # Check if it contains text patterns
                sample_val = df[col].dropna().iloc[0] if not df[col].dropna().empty else ""
                if isinstance(sample_val, str) and len(sample_val.split()) > 3:
                    type_mapping[col] = 'text'
                else:
                    type_mapping[col] = 'categorical'
        else:
            type_mapping[col] = 'other'
    return type_mapping

def get_recommended_visualizations(data_types: Dict[str, str], df: pd.DataFrame) -> List[Dict]:
    """Get recommended visualizations based on data types"""
    recommendations = []
    numeric_cols = [col for col, dtype in data_types.items() if dtype == 'numeric']
    categorical_cols = [col for col, dtype in data_types.items() if dtype in ['categorical', 'categorical_numeric']]
    datetime_cols = [col for col, dtype in data_types.items() if dtype == 'datetime']
    text_cols = [col for col, dtype in data_types.items() if dtype == 'text']
    
    # Univariate analysis
    for col in numeric_cols:
        recommendations.append({'type': 'histogram', 'columns': [col], 'title': f'Histogram of {col}'})
        recommendations.append({'type': 'box', 'columns': [col], 'title': f'Box Plot of {col}'})
        recommendations.append({'type': 'violin', 'columns': [col], 'title': f'Violin Plot of {col}'})
        recommendations.append({'type': 'density', 'columns': [col], 'title': f'Density Plot of {col}'})
    
    for col in categorical_cols:
        recommendations.append({'type': 'bar', 'columns': [col], 'title': f'Bar Chart of {col}'})
        if df[col].nunique() < 10:
            recommendations.append({'type': 'pie', 'columns': [col], 'title': f'Pie Chart of {col}'})
            recommendations.append({'type': 'donut', 'columns': [col], 'title': f'Donut Chart of {col}'})
    
    # Bivariate analysis
    if len(numeric_cols) >= 2:
        for i in range(len(numeric_cols)):
            for j in range(i+1, len(numeric_cols)):
                recommendations.append({'type': 'scatter', 'columns': [numeric_cols[i], numeric_cols[j]], 
                                       'title': f'Scatter Plot: {numeric_cols[i]} vs {numeric_cols[j]}'})
    
    if numeric_cols and categorical_cols:
        for num_col in numeric_cols[:3]:
            for cat_col in categorical_cols[:3]:
                recommendations.append({'type': 'grouped_bar', 'columns': [cat_col, num_col], 
                                       'title': f'{num_col} by {cat_col}'})
                recommendations.append({'type': 'violin', 'columns': [cat_col, num_col], 
                                       'title': f'Violin Plot: {num_col} by {cat_col}'})
    
    # Multivariate analysis
    if len(numeric_cols) >= 3:
        recommendations.append({'type': 'correlation_matrix', 'columns': numeric_cols, 
                               'title': 'Correlation Matrix'})
        recommendations.append({'type': 'pca', 'columns': numeric_cols, 
                               'title': 'PCA Visualization'})
        if _has_umap:
            recommendations.append({'type': 'umap', 'columns': numeric_cols, 
                                   'title': 'UMAP Visualization'})
        recommendations.append({'type': 'parallel_coordinates', 'columns': numeric_cols[:5], 
                               'title': 'Parallel Coordinates'})
        recommendations.append({'type': 'radar', 'columns': numeric_cols[:5], 
                               'title': 'Radar Chart'})
    
    # Time series analysis
    if datetime_cols and numeric_cols:
        for dt_col in datetime_cols[:2]:
            for num_col in numeric_cols[:3]:
                recommendations.append({'type': 'time_series', 'columns': [dt_col, num_col], 
                                       'title': f'Time Series: {num_col} over time'})
                if _has_statsmodels:
                    recommendations.append({'type': 'decomposition', 'columns': [dt_col, num_col], 
                                           'title': f'Time Series Decomposition: {num_col}'})
    
    # Text analysis
    for text_col in text_cols:
        recommendations.append({'type': 'wordcloud', 'columns': [text_col], 
                               'title': f'Word Cloud: {text_col}'})
        recommendations.append({'type': 'ngram', 'columns': [text_col], 
                               'title': f'N-gram Analysis: {text_col}'})
        if _has_sklearn and _has_nltk:
            recommendations.append({'type': 'sentiment', 'columns': [text_col], 
                                   'title': f'Sentiment Analysis: {text_col}'})
    
    return recommendations

# ---------- Enhanced Visualization Functions ----------
def create_histogram(df, col, nbins=30, title=None):
    """Create histogram with optimal bin sizing"""
    if not _has_plotly:
        return None
    title = title or f"Distribution of {col}"
    fig = px.histogram(df, x=col, nbins=nbins, title=title)
    return fig

def create_density_plot(df, col, title=None):
    """Create density plot"""
    if not _has_plotly:
        return None
    title = title or f"Density of {col}"
    fig = px.density_contour(df, x=col, title=title)
    fig.update_traces(contours_coloring="fill", contours_showlabels=True)
    return fig

def create_violin_plot(df, x_col, y_col=None, title=None):
    """Create violin plot"""
    if not _has_plotly:
        return None
    if y_col:
        title = title or f"Violin Plot: {y_col} by {x_col}"
        fig = px.violin(df, x=x_col, y=y_col, box=True, points="all", title=title)
    else:
        title = title or f"Violin Plot: {x_col}"
        fig = px.violin(df, y=x_col, box=True, points="all", title=title)
    return fig

def create_pie_chart(df, col, title=None):
    """Create pie chart"""
    if not _has_plotly:
        return None
    title = title or f"Distribution of {col}"
    value_counts = df[col].value_counts().reset_index()
    value_counts.columns = [col, 'count']
    fig = px.pie(value_counts, names=col, values='count', title=title)
    return fig

def create_donut_chart(df, col, title=None):
    """Create donut chart"""
    if not _has_plotly:
        return None
    title = title or f"Distribution of {col}"
    value_counts = df[col].value_counts().reset_index()
    value_counts.columns = [col, 'count']
    fig = px.pie(value_counts, names=col, values='count', title=title, hole=0.4)
    return fig

def create_treemap(df, path_cols, value_col, title=None):
    """Create treemap chart"""
    if not _has_plotly or len(path_cols) < 1:
        return None
    title = title or f"Treemap: {value_col} by {', '.join(path_cols)}"
    fig = px.treemap(df, path=path_cols, values=value_col, title=title)
    return fig

def create_correlation_matrix(df, columns, title=None):
    """Create correlation matrix heatmap"""
    if not _has_plotly or len(columns) < 2:
        return None
    title = title or "Correlation Matrix"
    corr_matrix = df[columns].corr()
    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", title=title)
    return fig

def create_grouped_bar_chart(df, cat_col, num_col, title=None):
    """Create grouped bar chart"""
    if not _has_plotly:
        return None
    title = title or f"{num_col} by {cat_col}"
    agg_df = df.groupby(cat_col)[num_col].mean().reset_index()
    fig = px.bar(agg_df, x=cat_col, y=num_col, title=title)
    return fig

def create_stacked_bar_chart(df, cat_cols, num_col, title=None):
    """Create stacked bar chart"""
    if not _has_plotly or len(cat_cols) < 2:
        return None
    title = title or f"{num_col} by {', '.join(cat_cols)}"
    pivot_df = df.pivot_table(values=num_col, index=cat_cols[0], columns=cat_cols[1], aggfunc='mean')
    fig = px.bar(pivot_df, barmode='stack', title=title)
    return fig

def create_small_multiples(df, facet_col, x_col, y_col, title=None):
    """Create small multiples/facet grid"""
    if not _has_plotly:
        return None
    title = title or f"{y_col} vs {x_col} by {facet_col}"
    fig = px.scatter(df, x=x_col, y=y_col, facet_col=facet_col, title=title)
    return fig

def create_pca_visualization(df, columns, color_col=None, title=None):
    """Create PCA visualization"""
    if not _has_sklearn or not _has_plotly or len(columns) < 2:
        return None
    
    # Prepare data
    X = df[columns].dropna()
    if len(X) < 2:
        return None
        
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # Create result dataframe
    result_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
    
    # Add color column if specified
    if color_col and color_col in df.columns:
        result_df[color_col] = df.loc[X.index, color_col].values
    
    title = title or "PCA Visualization"
    if color_col:
        fig = px.scatter(result_df, x='PC1', y='PC2', color=color_col, title=title)
    else:
        fig = px.scatter(result_df, x='PC1', y='PC2', title=title)
    
    # Add variance explained to title
    variance_ratio = pca.explained_variance_ratio_
    fig.update_layout(
        title=f"{title}<br>Variance Explained: PC1: {variance_ratio[0]:.2%}, PC2: {variance_ratio[1]:.2%}"
    )
    return fig

def create_tsne_visualization(df, columns, color_col=None, title=None, perplexity=30):
    """Create t-SNE visualization"""
    if not _has_sklearn or not _has_plotly or len(columns) < 2:
        return None
    
    # Prepare data
    X = df[columns].dropna()
    if len(X) < 2:
        return None
        
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, perplexity=min(perplexity, len(X)-1), random_state=42)
    X_tsne = tsne.fit_transform(X_scaled)
    
    # Create result dataframe
    result_df = pd.DataFrame(X_tsne, columns=['t-SNE1', 't-SNE2'])
    
    # Add color column if specified
    if color_col and color_col in df.columns:
        result_df[color_col] = df.loc[X.index, color_col].values
    
    title = title or "t-SNE Visualization"
    if color_col:
        fig = px.scatter(result_df, x='t-SNE1', y='t-SNE2', color=color_col, title=title)
    else:
        fig = px.scatter(result_df, x='t-SNE1', y='t-SNE2', title=title)
    return fig

def create_umap_visualization(df, columns, color_col=None, title=None):
    """Create UMAP visualization"""
    if not _has_umap or not _has_plotly or len(columns) < 2:
        return None
    
    # Prepare data
    X = df[columns].dropna()
    if len(X) < 2:
        return None
        
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply UMAP
    reducer = umap.UMAP(random_state=42)
    X_umap = reducer.fit_transform(X_scaled)
    
    # Create result dataframe
    result_df = pd.DataFrame(X_umap, columns=['UMAP1', 'UMAP2'])
    
    # Add color column if specified
    if color_col and color_col in df.columns:
        result_df[color_col] = df.loc[X.index, color_col].values
    
    title = title or "UMAP Visualization"
    if color_col:
        fig = px.scatter(result_df, x='UMAP1', y='UMAP2', color=color_col, title=title)
    else:
        fig = px.scatter(result_df, x='UMAP1', y='UMAP2', title=title)
    return fig

def create_kmeans_clustering(df, columns, n_clusters=3, title=None):
    """Create K-means clustering visualization"""
    if not _has_sklearn or not _has_plotly or len(columns) < 2:
        return None
    
    # Prepare data
    X = df[columns].dropna()
    if len(X) < n_clusters:
        return None
        
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply K-means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Create result dataframe with first two dimensions for visualization
    if len(columns) >= 2:
        result_df = pd.DataFrame({
            'x': X_scaled[:, 0],
            'y': X_scaled[:, 1],
            'cluster': clusters
        })
    else:
        # If only one column, create synthetic second dimension
        result_df = pd.DataFrame({
            'x': X_scaled[:, 0],
            'y': np.zeros(len(X_scaled)),
            'cluster': clusters
        })
    
    title = title or f"K-means Clustering (k={n_clusters})"
    fig = px.scatter(result_df, x='x', y='y', color='cluster', title=title)
    return fig

def create_dbscan_clustering(df, columns, eps=0.5, min_samples=5, title=None):
    """Create DBSCAN clustering visualization"""
    if not _has_sklearn or not _has_plotly or len(columns) < 2:
        return None
    
    # Prepare data
    X = df[columns].dropna()
    if len(X) < min_samples:
        return None
        
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Apply DBSCAN
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = dbscan.fit_predict(X_scaled)
    
    # Create result dataframe with first two dimensions for visualization
    if len(columns) >= 2:
        result_df = pd.DataFrame({
            'x': X_scaled[:, 0],
            'y': X_scaled[:, 1],
            'cluster': clusters
        })
    else:
        # If only one column, create synthetic second dimension
        result_df = pd.DataFrame({
            'x': X_scaled[:, 0],
            'y': np.zeros(len(X_scaled)),
            'cluster': clusters
        })
    
    title = title or f"DBSCAN Clustering (eps={eps}, min_samples={min_samples})"
    fig = px.scatter(result_df, x='x', y='y', color='cluster', title=title)
    return fig

def create_parallel_coordinates(df, columns, color_col=None, title=None):
    """Create parallel coordinates plot"""
    if not _has_plotly or len(columns) < 2:
        return None
    
    title = title or "Parallel Coordinates"
    
    if color_col and color_col in df.columns:
        fig = px.parallel_coordinates(df, dimensions=columns, color=color_col, title=title)
    else:
        fig = px.parallel_coordinates(df, dimensions=columns, title=title)
    return fig

def create_radar_chart(df, columns, category_col=None, title=None):
    """Create radar chart"""
    if not _has_plotly or len(columns) < 2:
        return None
    
    # Normalize data for radar chart
    df_normalized = df[columns].copy()
    for col in columns:
        if df_normalized[col].max() != df_normalized[col].min():
            df_normalized[col] = (df_normalized[col] - df_normalized[col].min()) / (df_normalized[col].max() - df_normalized[col].min())
    
    if category_col and category_col in df.columns:
        df_normalized[category_col] = df[category_col]
        fig = px.line_polar(df_normalized, r=columns[0], theta=columns[0], line_close=True, 
                           color=category_col, title=title or "Radar Chart")
        # Add more dimensions
        for col in columns[1:]:
            fig.add_trace(go.Scatterpolar(
                r=df_normalized[col],
                theta=[col]*len(df_normalized),
                fill='toself',
                name=col
            ))
    else:
        fig = px.line_polar(df_normalized, r=columns[0], theta=columns[0], line_close=True, 
                           title=title or "Radar Chart")
        # Add more dimensions
        for col in columns[1:]:
            fig.add_trace(go.Scatterpolar(
                r=df_normalized[col],
                theta=[col]*len(df_normalized),
                fill='toself',
                name=col
            ))
    
    return fig

def create_time_series_plot(df, date_col, value_col, title=None):
    """Create time series plot"""
    if not _has_plotly:
        return None
    
    title = title or f"Time Series: {value_col}"
    fig = px.line(df, x=date_col, y=value_col, title=title)
    return fig

def create_time_series_decomposition(df, date_col, value_col, period=30, title=None):
    """Create time series decomposition"""
    if not _has_statsmodels or not _has_plotly:
        return None
    
    # Prepare data
    ts_df = df[[date_col, value_col]].dropna().set_index(date_col).sort_index()
    if len(ts_df) < period * 2:
        return None
    
    # Decompose
    decomposition = seasonal_decompose(ts_df[value_col], period=period, model='additive')
    
    # Create subplots
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=4, cols=1, subplot_titles=('Observed', 'Trend', 'Seasonal', 'Residual'))
    
    # Observed
    fig.add_trace(go.Scatter(x=ts_df.index, y=ts_df[value_col], mode='lines', name='Observed'), row=1, col=1)
    
    # Trend
    fig.add_trace(go.Scatter(x=ts_df.index, y=decomposition.trend, mode='lines', name='Trend'), row=2, col=1)
    
    # Seasonal
    fig.add_trace(go.Scatter(x=ts_df.index, y=decomposition.seasonal, mode='lines', name='Seasonal'), row=3, col=1)
    
    # Residual
    fig.add_trace(go.Scatter(x=ts_df.index, y=decomposition.resid, mode='lines', name='Residual'), row=4, col=1)
    
    fig.update_layout(height=800, title_text=title or f"Time Series Decomposition: {value_col}")
    return fig

def create_autocorrelation_plot(df, date_col, value_col, title=None):
    """Create autocorrelation plot"""
    if not _has_statsmodels or not _has_plotly:
        return None
    
    # Prepare data
    ts_df = df[[date_col, value_col]].dropna().set_index(date_col).sort_index()
    if len(ts_df) < 2:
        return None
    
    title = title or f"Autocorrelation: {value_col}"
    
    # Create subplots
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=2, cols=1, subplot_titles=('Autocorrelation', 'Partial Autocorrelation'))
    
    # ACF
    acf_fig = plot_acf(ts_df[value_col], lags=min(40, len(ts_df)//2))
    for trace in acf_fig.get_children():
        if hasattr(trace, 'data'):
            for data in trace.data:
                fig.add_trace(data, row=1, col=1)
    
    # PACF
    pacf_fig = plot_pacf(ts_df[value_col], lags=min(40, len(ts_df)//2))
    for trace in pacf_fig.get_children():
        if hasattr(trace, 'data'):
            for data in trace.data:
                fig.add_trace(data, row=2, col=1)
    
    fig.update_layout(height=600, title_text=title)
    return fig

def create_choropleth_map(df, geojson, location_col, color_col, title=None):
    """Create choropleth map"""
    if not _has_plotly:
        return None
    
    title = title or f"Choropleth Map: {color_col}"
    fig = px.choropleth(df, geojson=geojson, locations=location_col, color=color_col, title=title)
    return fig

def create_point_map(df, lat_col, lon_col, color_col=None, size_col=None, title=None):
    """Create point map"""
    if not _has_plotly:
        return None
    
    title = title or "Point Map"
    if color_col and size_col:
        fig = px.scatter_mapbox(df, lat=lat_col, lon=lon_col, color=color_col, size=size_col, title=title)
    elif color_col:
        fig = px.scatter_mapbox(df, lat=lat_col, lon=lon_col, color=color_col, title=title)
    elif size_col:
        fig = px.scatter_mapbox(df, lat=lat_col, lon=lon_col, size=size_col, title=title)
    else:
        fig = px.scatter_mapbox(df, lat=lat_col, lon=lon_col, title=title)
    
    fig.update_layout(mapbox_style="open-street-map")
    return fig

def create_wordcloud(text_series, title=None):
    """Create word cloud"""
    if not _has_wordcloud:
        return None
    
    # Combine all text
    text = ' '.join(text_series.dropna().astype(str))
    
    # Generate word cloud
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    
    # Convert to image
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title or "Word Cloud")
    
    # Save to buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plt.close()
    
    return buf

def create_ngram_analysis(text_series, n=1, top_n=20, title=None):
    """Create n-gram analysis"""
    if not _has_counter:
        return None
    
    # Combine all text
    text = ' '.join(text_series.dropna().astype(str))
    
    # Tokenize and create n-grams
    tokens = text.split()
    ngrams = zip(*[tokens[i:] for i in range(n)])
    ngram_counts = Counter([' '.join(gram) for gram in ngrams])
    
    # Get top n-grams
    top_ngrams = ngram_counts.most_common(top_n)
    
    # Create bar chart
    ngram_df = pd.DataFrame(top_ngrams, columns=['ngram', 'count'])
    title = title or f"Top {n}-grams"
    fig = px.bar(ngram_df, x='count', y='ngram', orientation='h', title=title)
    return fig

def create_sentiment_analysis(text_series, title=None):
    """Create sentiment analysis visualization"""
    if not _has_nltk or not _has_plotly:
        return None
    
    # Download VADER lexicon if needed
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        nltk.download('vader_lexicon')
    
    # Analyze sentiment
    sia = SentimentIntensityAnalyzer()
    sentiments = text_series.dropna().apply(lambda x: sia.polarity_scores(str(x)))
    sentiment_df = pd.DataFrame(list(sentiments))
    
    # Create distribution plot
    title = title or "Sentiment Distribution"
    fig = px.histogram(sentiment_df, x='compound', nbins=20, title=title)
    return fig

def create_network_graph(edge_df, source_col, target_col, weight_col=None, title=None):
    """Create network graph"""
    if not _has_networkx or not _has_plotly:
        return None
    
    # Create graph
    G = nx.from_pandas_edgelist(edge_df, source=source_col, target=target_col, edge_attr=weight_col)
    
    # Create node positions
    pos = nx.spring_layout(G)
    
    # Create edge traces
    edge_traces = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_trace = go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None],
            line=dict(width=0.5, color='#888'),
            hoverinfo='none',
            mode='lines')
        edge_traces.append(edge_trace)
    
    # Create node trace
    node_x = []
    node_y = []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        marker=dict(
            showscale=True,
            colorscale='YlGnBu',
            size=10,
            colorbar=dict(thickness=15, title='Node Connections'),
            line_width=2))
    
    # Create figure
    fig = go.Figure(data=edge_traces + [node_trace],
                   layout=go.Layout(
                       title=title or 'Network Graph',
                       showlegend=False,
                       hovermode='closest',
                       margin=dict(b=20, l=5, r=5, t=40),
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                   )
    return fig

def create_qq_plot(df, col, title=None):
    """Create Q-Q plot"""
    if not _has_statsmodels or not _has_plotly:
        return None
    
    import scipy.stats as stats
    # Calculate theoretical quantiles
    theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(df[col].dropna())))
    # Calculate sample quantiles
    sample_quantiles = np.quantile(df[col].dropna(), np.linspace(0.01, 0.99, len(df[col].dropna())))
    
    # Create Q-Q plot
    title = title or f"Q-Q Plot: {col}"
    fig = px.scatter(x=theoretical_quantiles, y=sample_quantiles, title=title)
    fig.add_trace(go.Scatter(x=theoretical_quantiles, y=theoretical_quantiles, mode='lines', name='Theoretical'))
    fig.update_layout(xaxis_title='Theoretical Quantiles', yaxis_title='Sample Quantiles')
    return fig

# ---------- Enhanced EDA UI Components ----------
def render_eda_dashboard(df):
    """Render enhanced EDA dashboard"""
    st.header("Data Exploration")
    
    # Detect data types
    data_types = detect_data_types(df)
    
    # Create tabs for different analysis types
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "Data Overview", "Univariate Analysis", "Bivariate Analysis", "Multivariate Analysis",
        "Time Series Analysis", "Text Analysis", "Advanced Statistics", "Custom Analysis"
    ])
    
    with tab1:
        render_data_overview(df, data_types)
    
    with tab2:
        render_univariate_analysis(df, data_types)
    
    with tab3:
        render_bivariate_analysis(df, data_types)
    
    with tab4:
        render_multivariate_analysis(df, data_types)
    
    with tab5:
        render_time_series_analysis(df, data_types)
    
    with tab6:
        render_text_analysis(df, data_types)
    
    with tab7:
        render_advanced_statistics(df, data_types)
    
    with tab8:
        render_custom_analysis(df, data_types)

def render_data_overview(df, data_types):
    """Render data overview section"""
    st.subheader("Data Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Dataset Shape:**", df.shape)
        st.write("**Data Types:**")
        for col, dtype in data_types.items():
            st.write(f"- {col}: {dtype}")
    
    with col2:
        st.write("**Missing Values:**")
        missing = df.isna().sum()
        for col, count in missing[missing > 0].items():
            st.write(f"- {col}: {count} ({count/len(df):.2%})")
    
    # Display sample data
    st.subheader("Sample Data")
    st.dataframe(df.head(10))
    
    # Display summary statistics
    st.subheader("Summary Statistics")
    st.dataframe(df.describe())

def render_univariate_analysis(df, data_types):
    """Render univariate analysis section"""
    st.subheader("Univariate Analysis")
    
    # Get column types
    numeric_cols = [col for col, dtype in data_types.items() if dtype == 'numeric']
    categorical_cols = [col for col, dtype in data_types.items() if dtype in ['categorical', 'categorical_numeric']]
    
    col1, col2 = st.columns(2)
    
    with col1:
        if numeric_cols:
            selected_num_col = st.selectbox("Select numeric column", numeric_cols, key="univariate_num")
            if selected_num_col:
                # Display distribution plots
                plot_type = st.radio("Select plot type", 
                                    ["Histogram", "Box Plot", "Violin Plot", "Density Plot", "Q-Q Plot"],
                                    key="univariate_plot_type")
                
                fig = None #Initialize fig to avoid UnboundLocalError
                if plot_type == "Histogram":
                    bins = st.slider("Number of bins", 5, 100, 30, key="hist_bins")
                    fig = create_histogram(df, selected_num_col, bins)
                elif plot_type == "Box Plot":
                    fig = create_violin_plot(df, selected_num_col)
                elif plot_type == "Violin Plot":
                    fig = create_violin_plot(df, selected_num_col)
                elif plot_type == "Density Plot":
                    fig = create_density_plot(df, selected_num_col)
                elif plot_type == "Q-Q Plot":
                    fig = create_qq_plot(df, selected_num_col)
                
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if categorical_cols:
            selected_cat_col = st.selectbox("Select categorical column", categorical_cols, key="univariate_cat")
            if selected_cat_col:
                # Display categorical plots
                plot_type = st.radio("Select plot type", 
                                    ["Bar Chart", "Pie Chart", "Donut Chart", "Treemap"],
                                    key="categorical_plot_type")
                
                fig = None #Initialize fig to avoid UnboundLocalError
                if plot_type == "Bar Chart":
                    # Fix: Get value counts and properly name columns
                    value_counts = df[selected_cat_col].value_counts().reset_index()
                    value_counts.columns = ['category', 'count']
                    fig = px.bar(value_counts, x='category', y='count', title=f"Distribution of {selected_cat_col}")
                elif plot_type == "Pie Chart":
                    fig = create_pie_chart(df, selected_cat_col)
                elif plot_type == "Donut Chart":
                    fig = create_donut_chart(df, selected_cat_col)
                elif plot_type == "Treemap":
                    # For treemap, we need a value column - use count
                    value_col = st.selectbox("Select value column", numeric_cols, key="treemap_value")
                    if value_col:
                        fig = create_treemap(df, [selected_cat_col], value_col)
                
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

def render_bivariate_analysis(df, data_types):
    """Render bivariate analysis section"""
    st.subheader("Bivariate Analysis")
    
    # Get column types
    numeric_cols = [col for col, dtype in data_types.items() if dtype == 'numeric']
    categorical_cols = [col for col, dtype in data_types.items() if dtype in ['categorical', 'categorical_numeric']]
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Scatter plots for numeric-numeric relationships
        if len(numeric_cols) >= 2:
            st.write("**Numeric vs Numeric**")
            x_col = st.selectbox("X axis", numeric_cols, key="scatter_x")
            y_col = st.selectbox("Y axis", numeric_cols, key="scatter_y")
            
            if x_col and y_col:
                color_col = st.selectbox("Color by", [None] + categorical_cols, key="scatter_color")
                fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=f"{y_col} vs {x_col}")
                st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Grouped plots for categorical-numeric relationships
        if numeric_cols and categorical_cols:
            st.write("**Categorical vs Numeric**")
            cat_col = st.selectbox("Categorical column", categorical_cols, key="grouped_cat")
            num_col = st.selectbox("Numeric column", numeric_cols, key="grouped_num")
            
            if cat_col and num_col:
                plot_type = st.radio("Plot type", ["Box Plot", "Violin Plot", "Bar Chart"], key="grouped_plot_type")
                
                if plot_type == "Box Plot":
                    fig = px.box(df, x=cat_col, y=num_col, title=f"{num_col} by {cat_col}")
                elif plot_type == "Violin Plot":
                    fig = px.violin(df, x=cat_col, y=num_col, title=f"{num_col} by {cat_col}")
                elif plot_type == "Bar Chart":
                    agg_df = df.groupby(cat_col)[num_col].mean().reset_index()
                    fig = px.bar(agg_df, x=cat_col, y=num_col, title=f"Mean {num_col} by {cat_col}")
                
                st.plotly_chart(fig, use_container_width=True)
    
    # Correlation matrix
    if len(numeric_cols) >= 2:
        st.subheader("Correlation Matrix")
        selected_cols = st.multiselect("Select columns for correlation", numeric_cols, default=numeric_cols[:5])
        if len(selected_cols) >= 2:
            fig = create_correlation_matrix(df, selected_cols)
            if fig:
                st.plotly_chart(fig, use_container_width=True)

def render_multivariate_analysis(df, data_types):
    """Render multivariate analysis section"""
    st.subheader("Multivariate Analysis")
    
    numeric_cols = [col for col, dtype in data_types.items() if dtype == 'numeric']
    categorical_cols = [col for col, dtype in data_types.items() if dtype in ['categorical', 'categorical_numeric']]
    
    if len(numeric_cols) < 2:
        st.warning("Need at least 2 numeric columns for multivariate analysis")
        return
    
    analysis_type = st.selectbox("Select analysis type", 
                                ["PCA", "t-SNE", "UMAP", "K-means Clustering", "DBSCAN Clustering", 
                                 "Parallel Coordinates", "Radar Chart"],
                                key="multivariate_type")
    
    selected_cols = st.multiselect("Select columns for analysis", numeric_cols, default=numeric_cols[:5])
    
    if len(selected_cols) < 2:
        st.warning("Please select at least 2 columns")
        return
    
    color_col = st.selectbox("Color by", [None] + categorical_cols, key="multivariate_color")
    
    fig = None #Initialize fig to avoid UnboundLocalError
    if analysis_type == "PCA":
        fig = create_pca_visualization(df, selected_cols, color_col)
    elif analysis_type == "t-SNE":
        perplexity = st.slider("Perplexity", 5, 50, 30, key="tsne_perplexity")
        fig = create_tsne_visualization(df, selected_cols, color_col, perplexity=perplexity)
    elif analysis_type == "UMAP" and _has_umap:
        fig = create_umap_visualization(df, selected_cols, color_col)
    elif analysis_type == "K-means Clustering":
        n_clusters = st.slider("Number of clusters", 2, 10, 3, key="kmeans_clusters")
        fig = create_kmeans_clustering(df, selected_cols, n_clusters)
    elif analysis_type == "DBSCAN Clustering":
        eps = st.slider("EPS", 0.1, 2.0, 0.5, 0.1, key="dbscan_eps")
        min_samples = st.slider("Min samples", 2, 20, 5, key="dbscan_min_samples")
        fig = create_dbscan_clustering(df, selected_cols, eps, min_samples)
    elif analysis_type == "Parallel Coordinates":
        fig = create_parallel_coordinates(df, selected_cols, color_col)
    elif analysis_type == "Radar Chart":
        fig = create_radar_chart(df, selected_cols, color_col)
    
    if fig:
        st.plotly_chart(fig, use_container_width=True)

def render_time_series_analysis(df, data_types):
    """Render time series analysis section"""
    st.subheader("Time Series Analysis")
    
    datetime_cols = [col for col, dtype in data_types.items() if dtype == 'datetime']
    numeric_cols = [col for col, dtype in data_types.items() if dtype == 'numeric']
    
    if not datetime_cols:
        st.warning("No datetime columns found for time series analysis")
        return
    
    if not numeric_cols:
        st.warning("No numeric columns found for time series analysis")
        return
    
    date_col = st.selectbox("Select date column", datetime_cols, key="ts_date")
    value_col = st.selectbox("Select value column", numeric_cols, key="ts_value")
    
    if date_col and value_col:
        analysis_type = st.selectbox("Select analysis type", 
                                    ["Time Series Plot", "Decomposition", "Autocorrelation"],
                                    key="ts_analysis_type")
        
        if analysis_type == "Time Series Plot":
            fig = create_time_series_plot(df, date_col, value_col)
        elif analysis_type == "Decomposition":
            period = st.slider("Seasonal period", 7, 365, 30, key="decomposition_period")
            fig = create_time_series_decomposition(df, date_col, value_col, period)
        elif analysis_type == "Autocorrelation":
            fig = create_autocorrelation_plot(df, date_col, value_col)
        
        if fig:
            st.plotly_chart(fig, use_container_width=True)

def render_text_analysis(df, data_types):
    """Render text analysis section"""
    st.subheader("Text Analysis")
    
    text_cols = [col for col, dtype in data_types.items() if dtype == 'text']
    
    if not text_cols:
        st.warning("No text columns found for text analysis")
        return
    
    text_col = st.selectbox("Select text column", text_cols, key="text_col")
    
    if text_col:
        analysis_type = st.selectbox("Select analysis type", 
                                    ["Word Cloud", "N-gram Analysis", "Sentiment Analysis"],
                                    key="text_analysis_type")
        
        if analysis_type == "Word Cloud":
            img_buf = create_wordcloud(df[text_col])
            if img_buf:
                st.image(img_buf, use_container_width=True)
        elif analysis_type == "N-gram Analysis":
            n = st.slider("N-gram size", 1, 3, 1, key="ngram_size")
            top_n = st.slider("Top N", 5, 50, 20, key="top_ngrams")
            fig = create_ngram_analysis(df[text_col], n, top_n)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        elif analysis_type == "Sentiment Analysis":
            fig = create_sentiment_analysis(df[text_col])
            if fig:
                st.plotly_chart(fig, use_container_width=True)

def render_advanced_statistics(df, data_types):
    """Render advanced statistics section"""
    st.subheader("Advanced Statistics")
    
    numeric_cols = [col for col, dtype in data_types.items() if dtype == 'numeric']
    
    if not numeric_cols:
        st.warning("No numeric columns found for advanced statistics")
        return
    
    selected_col = st.selectbox("Select column", numeric_cols, key="advanced_stats_col")
    
    if selected_col:
        # Distribution comparison
        st.write("**Distribution Comparison**")
        compare_col = st.selectbox("Compare with", [None] + numeric_cols, key="compare_col")
        
        if compare_col:
            fig = ff.create_distplot([df[selected_col].dropna(), df[compare_col].dropna()], 
                                    [selected_col, compare_col], bin_size=0.2)
            st.plotly_chart(fig, use_container_width=True)
        
        # Statistical tests
        st.write("**Statistical Tests**")
        if st.button("Run Normality Test"):
            from scipy import stats
            stat, p = stats.shapiro(df[selected_col].dropna())
            st.write(f"Shapiro-Wilk Normality test: statistic={stat:.4f}, p-value={p:.4f}")
            if p > 0.05:
                st.write("Data looks normally distributed (fail to reject H0)")
            else:
                st.write("Data does not look normally distributed (reject H0)")

def render_custom_analysis(df, data_types):
    """Render custom analysis section"""
    st.subheader("Custom Analysis")
    
    # Get recommended visualizations
    recommendations = get_recommended_visualizations(data_types, df)
    
    st.write("**Recommended Visualizations**")
    for i, rec in enumerate(recommendations[:10]):  # Show top 10 recommendations
        if st.button(f"{i+1}. {rec['title']}", key=f"rec_{i}"):
            # Create the recommended visualization
            if rec['type'] == 'histogram':
                fig = create_histogram(df, rec['columns'][0])
            elif rec['type'] == 'box':
                fig = create_violin_plot(df, rec['columns'][0])
            elif rec['type'] == 'violin':
                if len(rec['columns']) > 1:
                    fig = create_violin_plot(df, rec['columns'][0], rec['columns'][1])
                else:
                    fig = create_violin_plot(df, rec['columns'][0])
            elif rec['type'] == 'density':
                fig = create_density_plot(df, rec['columns'][0])
            elif rec['type'] == 'bar':
                fig = px.bar(df[rec['columns'][0]].value_counts().reset_index(), 
                            x='index', y=rec['columns'][0])
            elif rec['type'] == 'pie':
                fig = create_pie_chart(df, rec['columns'][0])
            elif rec['type'] == 'donut':
                fig = create_donut_chart(df, rec['columns'][0])
            elif rec['type'] == 'scatter':
                fig = px.scatter(df, x=rec['columns'][0], y=rec['columns'][1])
            elif rec['type'] == 'grouped_bar':
                fig = create_grouped_bar_chart(df, rec['columns'][0], rec['columns'][1])
            elif rec['type'] == 'correlation_matrix':
                fig = create_correlation_matrix(df, rec['columns'])
            elif rec['type'] == 'pca':
                fig = create_pca_visualization(df, rec['columns'])
            elif rec['type'] == 'umap':
                fig = create_umap_visualization(df, rec['columns'])
            elif rec['type'] == 'parallel_coordinates':
                fig = create_parallel_coordinates(df, rec['columns'])
            elif rec['type'] == 'radar':
                fig = create_radar_chart(df, rec['columns'])
            elif rec['type'] == 'time_series':
                fig = create_time_series_plot(df, rec['columns'][0], rec['columns'][1])
            elif rec['type'] == 'decomposition':
                fig = create_time_series_decomposition(df, rec['columns'][0], rec['columns'][1])
            elif rec['type'] == 'wordcloud':
                img_buf = create_wordcloud(df[rec['columns'][0]])
                if img_buf:
                    st.image(img_buf, use_container_width=True)
                fig = None
            elif rec['type'] == 'ngram':
                fig = create_ngram_analysis(df[rec['columns'][0]])
            elif rec['type'] == 'sentiment':
                fig = create_sentiment_analysis(df[rec['columns'][0]])
            
            if fig:
                st.plotly_chart(fig, use_container_width=True)

# ---------- Helpers ----------
def is_s3_path(path: str) -> bool:
    return isinstance(path, str) and path.startswith("s3://")

def read_from_s3(s3_path: str) -> bytes:
    if not _has_boto3:
        raise RuntimeError("boto3 not installed; S3 support unavailable")
    s3 = boto3.client("s3")
    _, rest = s3_path.split("s3://", 1)
    bucket, key = rest.split("/", 1)
    logger.info("Fetching s3://%s/%s", bucket, key)
    obj = s3.get_object(Bucket=bucket, Key=key)
    return obj["Body"].read()

def detect_file_type_from_name(name: str) -> str:
    name = (name or "").lower()
    if name.endswith(".csv"): return "csv"
    if name.endswith((".xls", ".xlsx")): return "excel"
    if name.endswith(".json"): return "json"
    if name.endswith(".parquet"): return "parquet"
    if name.endswith(".pdf"): return "pdf"
    return "unknown"

def extract_tables_from_pdf_bytes(content: bytes, filename: str) -> Tuple[pd.DataFrame, dict]:
    meta = {"source": filename, "method": None}
    # pdfplumber
    if _has_pdfplumber:
        try:
            with pdfplumber.open(io.BytesIO(content)) as pdf:
                frames = []
                for p in pdf.pages:
                    try:
                        t = p.extract_table()
                        if t and len(t) > 1:
                            df = pd.DataFrame(t[1:], columns=t[0])
                            frames.append(df)
                    except Exception:
                        continue
                if frames:
                    meta["method"] = "pdfplumber"
                    return pd.concat(frames, ignore_index=True), meta
        except Exception as e:
            logger.exception("pdfplumber extraction failed: %s", e)

    # camelot fallback
    if _has_camelot:
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(content); tmp.flush()
                tmp_path = tmp.name
            tables = camelot.read_pdf(tmp_path, pages="1-end")
            frames = [t.df for t in tables if getattr(t, "df", None) is not None and not t.df.empty]
            if frames:
                meta["method"] = "camelot"
                return pd.concat(frames, ignore_index=True), meta
        except Exception as e:
            logger.exception("camelot failed: %s", e)

    # tabula fallback
    if _has_tabula:
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(content); tmp.flush()
                tmp_path = tmp.name
            frames = tabula.read_pdf(tmp_path, pages="all", multiple_tables=True)
            frames = [pd.DataFrame(f) for f in frames if f is not None and not f.empty]
            if frames:
                meta["method"] = "tabula"
                return pd.concat(frames, ignore_index=True), meta
        except Exception as e:
            logger.exception("tabula failed: %s", e)

    raise RuntimeError("No tables found in PDF (pdfplumber/camelot/tabula attempts failed)")

def load_bytes_as_df(content: bytes, filename: str, file_type_hint: Optional[str]=None) -> Tuple[pd.DataFrame, dict]:
    file_type = file_type_hint or detect_file_type_from_name(filename)
    meta = {"source": filename, "file_type": file_type}
    try:
        if file_type == "csv" or filename.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        elif file_type == "excel" or filename.lower().endswith((".xls", ".xlsx")):
            df = pd.read_excel(io.BytesIO(content))
        elif file_type == "json" or filename.lower().endswith(".json"):
            df = pd.read_json(io.BytesIO(content))
        elif file_type == "parquet" or filename.lower().endswith(".parquet"):
            df = pd.read_parquet(io.BytesIO(content))
        elif file_type == "pdf" or filename.lower().endswith(".pdf"):
            df, pdf_meta = extract_tables_from_pdf_bytes(content, filename)
            meta.update(pdf_meta)
        else:
            raise ValueError("Unsupported file type: " + str(file_type))
        meta.update({"rows": len(df), "cols": list(df.columns)})
        return df, meta
    except Exception:
        logger.exception("Failed to load bytes as df for %s", filename)
        raise

# ---------- Cleaning / validation ----------
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df

def infer_and_cast(df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    for col in df.columns:
        ser = df[col]
        if pd.api.types.is_object_dtype(ser) or pd.api.types.is_string_dtype(ser):
            # attempt datetime
            try:
                parsed = pd.to_datetime(ser, errors="coerce", infer_datetime_format=True)
                if parsed.notna().sum() / max(1, n) >= threshold:
                    df[col] = parsed
                    continue
            except Exception:
                pass
            # attempt numeric
            try:
                cleaned = ser.astype(str).str.replace(r"[\$,]", "", regex=True)
                num = pd.to_numeric(cleaned, errors="coerce")
                if num.notna().sum() / max(1, n) >= threshold:
                    df[col] = num
                    continue
            except Exception:
                pass
    return df

def impute_missing(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    if not _has_imputer:
        logger.warning("sklearn SimpleImputer not installed; skipping imputation")
        return df
    
    # Get columns before transformation
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        strat = config.get("imputation", {}).get("numeric", "median")
        imp = SimpleImputer(strategy=strat)
        # Store transformed data in temporary variable
        transformed_num = imp.fit_transform(df[num_cols])
        # Assign back to DataFrame ensuring same column structure
        df[num_cols] = transformed_num
    
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        strat = config.get("imputation", {}).get("categorical", "most_frequent")
        imp = SimpleImputer(strategy=strat)
        # Store transformed data in temporary variable
        transformed_cat = imp.fit_transform(df[cat_cols])
        # Assign back to DataFrame ensuring same column structure
        df[cat_cols] = transformed_cat
    
    return df

def clip_outliers(df: pd.DataFrame, multiplier: float=1.5) -> Tuple[pd.DataFrame, Dict[str,int]]:
    df = df.copy()
    out_counts = {}
    num_cols = df.select_dtypes(include="number").columns
    for c in num_cols:
        Q1 = df[c].quantile(0.25)
        Q3 = df[c].quantile(0.75)
        IQR = Q3 - Q1
        lb = Q1 - multiplier * IQR
        ub = Q3 + multiplier * IQR
        mask = (df[c] < lb) | (df[c] > ub)
        cnt = int(mask.sum())
        if cnt:
            out_counts[c] = cnt
            df[c] = df[c].clip(lb, ub)
    return df, out_counts

def clean_text_columns(df: pd.DataFrame, preserve_punct: bool=False) -> pd.DataFrame:
    df = df.copy()
    text_cols = df.select_dtypes(include=["object"]).columns
    for c in text_cols:
        s = df[c].astype(str).str.strip()
        if not preserve_punct:
            s = s.replace(r"[^\w\s]", "", regex=True)
        s = s.replace(r"\s+", " ", regex=True)
        df[c] = s
    return df

# ---------- Schema Validation (simple + pandera) ----------
def simple_schema_validate(df: pd.DataFrame, schema_rules: Dict[str, Any]) -> Dict[str, List[str]]:
    issues = {}
    for col, rules in (schema_rules or {}).items():
        if col not in df.columns:
            if rules.get("required", False):
                issues[col] = ["Missing required column"]
            continue
        col_issues = []
        ser = df[col]
        t = rules.get("type")
        if t == "numeric":
            if not pd.api.types.is_numeric_dtype(ser):
                col_issues.append("Not numeric")
            else:
                if "min" in rules and ser.min() < rules["min"]:
                    col_issues.append(f"min < {rules['min']}")
                if "max" in rules and ser.max() > rules["max"]:
                    col_issues.append(f"max > {rules['max']}")
        if t == "date":
            if not pd.api.types.is_datetime64_any_dtype(ser):
                col_issues.append("Not datetime")
        if rules.get("required") and ser.isna().any():
            col_issues.append("Has missing values")
        if col_issues:
            issues[col] = col_issues
    return issues

def pandera_validate(df: pd.DataFrame, schema_rules: Dict[str, Any]) -> Dict[str, List[str]]:
    if not _has_pandera:
        raise RuntimeError("pandera not installed")
    columns = {}
    for col, r in (schema_rules or {}).items():
        checks = []
        if r.get("min") is not None:
            checks.append(Check(lambda s, m=r["min"]: s >= m, element_wise=False))
        if r.get("max") is not None:
            checks.append(Check(lambda s, M=r["max"]: s <= M, element_wise=False))
        if r.get("type") == "numeric":
            columns[col] = Column(float, checks=checks, nullable=not r.get("required", False))
        elif r.get("type") == "date":
            columns[col] = Column(pd.Timestamp, nullable=not r.get("required", False))
        else:
            columns[col] = Column(object, nullable=not r.get("required", False))
    schema = DataFrameSchema(columns)
    issues = {}
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as e:
        for row in e.failure_cases.to_dict(orient="records"):
            col = row.get("column")
            issues.setdefault(col, []).append(row.get("failure_case"))
    return issues

# ---------- Data Quality summary ----------
def generate_data_quality_summary(df: pd.DataFrame) -> Dict[str, Any]:
    summary = {}
    summary['rows'] = int(len(df))
    summary['cols'] = int(df.shape[1])
    missing = df.isna().sum()
    summary['missing_by_col'] = missing[missing>0].to_dict()
    summary['total_missing'] = int(missing.sum())
    summary['duplicates'] = int(df.duplicated().sum())
    dtypes = df.dtypes.apply(lambda x: x.name).to_dict()
    summary['dtypes'] = dtypes
    num_cols = df.select_dtypes(include="number").columns.tolist()
    stats = {}
    outlier_hints = {}
    for c in num_cols:
        ser = df[c].dropna()
        if ser.empty: continue
        desc = ser.describe().to_dict()
        stats[c] = {k: float(v) for k,v in desc.items()}
        if ser.std() > 0:
            z = (ser - ser.mean()) / ser.std()
            extreme = (z.abs() > 4).sum()
            if extreme > 0:
                outlier_hints[c] = int(extreme)
    summary['numeric_stats'] = stats
    summary['outlier_hints'] = outlier_hints
    cat_cols = df.select_dtypes(include=["object","category"]).columns.tolist()
    cat_card = {c: int(df[c].nunique()) for c in cat_cols}
    summary['categorical_cardinality'] = cat_card
    suggestions = []
    if summary['total_missing'] > 0:
        suggestions.append("Impute missing values (median for numeric, most frequent for categorical) or investigate source for missingness.")
    if summary['duplicates'] > 0:
        suggestions.append("Investigate duplicate rows; consider dedup by business keys or drop duplicates.")
    for c, cnt in outlier_hints.items():
        suggestions.append(f"Column '{c}' has {cnt} extreme values by z-score > 4 — consider clipping or investigating source.")
    for col, dt_name in dtypes.items():
        if dt_name == "object":
            if col in cat_card and cat_card[col] < 50:
                suggestions.append(f"Column '{col}' looks categorical. Consider casting to category to save memory.")
    if not suggestions:
        suggestions.append("No immediate automated remediation suggested — dataset looks healthy.")
    summary['remediation_suggestions'] = suggestions
    return summary

# ---------- Chart suggestion engine ----------
def generate_chart_suggestions(df: pd.DataFrame, max_cols: int=8) -> List[Dict[str,Any]]:
    specs = []
    n_cols = df.select_dtypes(include='number').columns.tolist()
    cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
    datetime_cols = df.select_dtypes(include='datetime').columns.tolist()
    # univariate numeric
    for c in n_cols[:max_cols]:
        specs.append({'type':'hist','col':c})
        specs.append({'type':'box','col':c})
        specs.append({'type':'violin','col':c})
        specs.append({'type':'density','col':c})
    # top correlated numeric pairs -> scatter
    if len(n_cols) >= 2:
        corr = df[n_cols].corr().abs()
        pairs = []
        for i in range(len(n_cols)):
            for j in range(i+1, len(n_cols)):
                pairs.append((n_cols[i], n_cols[j], corr.iloc[i,j]))
        pairs = sorted(pairs, key=lambda x: -x[2])
        for a,b,_ in pairs[:min(4, len(pairs))]:
            specs.append({'type':'scatter','x':a,'y':b})
    # categorical
    for c in cat_cols[:max_cols]:
        specs.append({'type':'bar','col':c})
        if df[c].nunique() < 10:
            specs.append({'type':'pie','col':c})
            specs.append({'type':'donut','col':c})
    # timeseries
    for dtcol in datetime_cols[:2]:
        numeric = n_cols[0] if n_cols else None
        if numeric:
            specs.append({'type':'timeseries','date_col':dtcol,'value_col':numeric})
            if _has_statsmodels:
                specs.append({'type':'decomposition','date_col':dtcol,'value_col':numeric})
                specs.append({'type':'autocorrelation','date_col':dtcol,'value_col':numeric})
    # text preview
    text_cols = [c for c in df.columns if df[c].dtype == object]
    for c in text_cols[:2]:
        specs.append({'type':'text_sample','col':c})
        specs.append({'type':'wordcloud','col':c})
        specs.append({'type':'ngram','col':c})
        if _has_nltk:
            specs.append({'type':'sentiment','col':c})
    # advanced EDA
    if len(n_cols) >= 3:
        specs.append({'type':'corr_heatmap','cols': n_cols[:min(10,len(n_cols))]})
        specs.append({'type':'scatter_matrix','cols': n_cols[:min(6,len(n_cols))]})
        if _has_sklearn:
            specs.append({'type':'pca','cols': n_cols[:min(10,len(n_cols))]})
            specs.append({'type':'kmeans','cols': n_cols[:min(10,len(n_cols))]})
            specs.append({'type':'dbscan','cols': n_cols[:min(10,len(n_cols))]})
        if _has_umap:
            specs.append({'type':'umap','cols': n_cols[:min(10,len(n_cols))]})
        specs.append({'type':'parallel_coordinates','cols': n_cols[:min(5,len(n_cols))]})
        specs.append({'type':'radar','cols': n_cols[:min(5,len(n_cols))]})
        specs.append({'type':'qq','col': n_cols[0]})
    if _has_networkx:
        # Check if we have potential network data
        potential_source = [c for c in df.columns if 'source' in c.lower() or 'from' in c.lower()]
        potential_target = [c for c in df.columns if 'target' in c.lower() or 'to' in c.lower()]
        if potential_source and potential_target:
            specs.append({'type':'network','source_col':potential_source[0],'target_col':potential_target[0]})
    return specs

# ---------- Rendering helpers ----------
def render_bokeh_in_streamlit(bokeh_obj, key: Optional[str]=None, use_container_width: bool=True):
    """
    Use streamlit-bokeh if available OR st.bokeh_chart if Bokeh==2.4.3.
    Always generate a unique key suffix to avoid duplicate-key collisions.
    """
    try:
        unique_key = (key or "") + "_" + uuid.uuid4().hex
        if _has_streamlit_bokeh:
            streamlit_bokeh(bokeh_obj, use_container_width=use_container_width, theme="streamlit", key=unique_key)
            return
        if BOKEH_VERSION and BOKEH_VERSION.startswith("2.4.3"):
            st.bokeh_chart(bokeh_obj, use_container_width=use_container_width)
            return
        st.warning("Bokeh rendering skipped: install streamlit-bokeh (recommended) or downgrade Bokeh to 2.4.3.")
    except Exception as e:
        logger.exception("render_bokeh_in_streamlit failed: %s", e)
        st.error(f"Bokeh render failed: {e}")

def render_plotly_chart(spec: Dict[str,Any], df: pd.DataFrame, container_width=True):
    if not _has_plotly:
        st.info("Plotly not installed; install plotly for rich interactive charts.")
        return
    t = spec.get('type')
    try:
        # Generate unique key based on chart type and column names
        if 'col' in spec:
            chart_key = f"plot_{t}_{spec['col']}_{uuid.uuid4().hex}"
        elif 'x' in spec and 'y' in spec:
            chart_key = f"plot_{t}_{spec['x']}_{spec['y']}_{uuid.uuid4().hex}"
        elif 'cols' in spec:
            chart_key = f"plot_{t}_{'_'.join(spec['cols'])}_{uuid.uuid4().hex}"
        else:
            chart_key = f"plot_{t}_{uuid.uuid4().hex}"
            
        if t == 'hist':
            c = spec['col']
            fig = px.histogram(df, x=c, nbins=50, title=f"Histogram of {c}", marginal='box')
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'box':
            c = spec['col']
            fig = px.box(df, y=c, points='outliers', title=f"Boxplot of {c}")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'violin':
            c = spec['col']
            fig = px.violin(df, y=c, box=True, points="all", title=f"Violin Plot of {c}")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'density':
            c = spec['col']
            fig = px.density_contour(df, x=c, title=f"Density of {c}")
            fig.update_traces(contours_coloring="fill", contours_showlabels=True)
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'scatter':
            fig = px.scatter(df, x=spec['x'], y=spec['y'], title=f"{spec['y']} vs {spec['x']}", trendline="ols")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'bar':
            c = spec['col']
            vc = df[c].value_counts().reset_index()
            vc.columns = ['category', 'count']
            fig = px.bar(vc, x='category', y='count', title=f"Counts for {c}")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'pie':
            c = spec['col']
            vc = df[c].value_counts().reset_index()
            vc.columns = ['category', 'count']
            fig = px.pie(vc, names='category', values='count', title=f"Distribution of {c}")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'donut':
            c = spec['col']
            vc = df[c].value_counts().reset_index()
            vc.columns = ['category', 'count']
            fig = px.pie(vc, names='category', values='count', title=f"Distribution of {c}", hole=0.4)
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'scatter_matrix':
            cols = spec['cols']
            fig = px.scatter_matrix(df, dimensions=cols, title='Scatter matrix')
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'timeseries':
            d = spec['date_col']; v = spec['value_col']
            agg = df.groupby(pd.Grouper(key=d, freq='M'))[v].mean().reset_index()
            fig = px.line(agg, x=d, y=v, title=f"{v} over time by {d}")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'decomposition':
            d = spec['date_col']; v = spec['value_col']
            ts_df = df[[d, v]].dropna().set_index(d).sort_index()
            if len(ts_df) >= 60:  # Need enough data for decomposition
                decomposition = seasonal_decompose(ts_df[v], period=30, model='additive')
                from plotly.subplots import make_subplots
                fig = make_subplots(rows=4, cols=1, subplot_titles=('Observed', 'Trend', 'Seasonal', 'Residual'))
                fig.add_trace(go.Scatter(x=ts_df.index, y=ts_df[v], mode='lines', name='Observed'), row=1, col=1)
                fig.add_trace(go.Scatter(x=ts_df.index, y=decomposition.trend, mode='lines', name='Trend'), row=2, col=1)
                fig.add_trace(go.Scatter(x=ts_df.index, y=decomposition.seasonal, mode='lines', name='Seasonal'), row=3, col=1)
                fig.add_trace(go.Scatter(x=ts_df.index, y=decomposition.resid, mode='lines', name='Residual'), row=4, col=1)
                fig.update_layout(height=800, title_text=f"Time Series Decomposition: {v}")
                st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'autocorrelation':
            d = spec['date_col']; v = spec['value_col']
            ts_df = df[[d, v]].dropna().set_index(d).sort_index()
            from plotly.subplots import make_subplots
            fig = make_subplots(rows=2, cols=1, subplot_titles=('Autocorrelation', 'Partial Autocorrelation'))
            # ACF
            acf_fig = plot_acf(ts_df[v], lags=min(40, len(ts_df)//2))
            for trace in acf_fig.get_children():
                if hasattr(trace, 'data'):
                    for data in trace.data:
                        fig.add_trace(data, row=1, col=1)
            # PACF
            pacf_fig = plot_pacf(ts_df[v], lags=min(40, len(ts_df)//2))
            for trace in pacf_fig.get_children():
                if hasattr(trace, 'data'):
                    for data in trace.data:
                        fig.add_trace(data, row=2, col=1)
            fig.update_layout(height=600, title_text=f"Autocorrelation: {v}")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'text_sample':
            c = spec['col']
            sample = df[c].dropna().astype(str).head(10).to_list()
            st.write(f"Text sample from {c}:"); st.write(sample)
        elif t == 'corr_heatmap':
            cols = spec.get('cols')
            cm = df[cols].corr()
            fig = px.imshow(cm, text_auto=True, title="Correlation heatmap")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'pca' and _has_sklearn:
            cols = spec.get('cols')
            X = df[cols].dropna()
            # standardize -> PCA -> 2D scatter
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            pca = PCA(n_components=2)
            proj = pca.fit_transform(Xs)
            proj_df = pd.DataFrame(proj, columns=["pc1","pc2"])
            fig = px.scatter(proj_df, x="pc1", y="pc2", title="PCA (2 components)")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'kmeans' and _has_sklearn:
            cols = spec.get('cols')
            X = df[cols].dropna()
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            kmeans = KMeans(n_clusters=3, random_state=42)
            clusters = kmeans.fit_predict(Xs)
            proj_df = pd.DataFrame(Xs, columns=cols).reset_index(drop=True)
            proj_df['cluster'] = clusters
            fig = px.scatter(proj_df, x=cols[0], y=cols[1], color='cluster', title="K-means Clustering")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'dbscan' and _has_sklearn:
            cols = spec.get('cols')
            X = df[cols].dropna()
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            dbscan = DBSCAN(eps=0.5, min_samples=5)
            clusters = dbscan.fit_predict(Xs)
            proj_df = pd.DataFrame(Xs, columns=cols).reset_index(drop=True)
            proj_df['cluster'] = clusters
            fig = px.scatter(proj_df, x=cols[0], y=cols[1], color='cluster', title="DBSCAN Clustering")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'umap' and _has_umap:
            cols = spec.get('cols')
            X = df[cols].dropna()
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            reducer = umap.UMAP(random_state=42)
            proj = reducer.fit_transform(Xs)
            proj_df = pd.DataFrame(proj, columns=["umap1","umap2"])
            fig = px.scatter(proj_df, x="umap1", y="umap2", title="UMAP Visualization")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'parallel_coordinates':
            cols = spec.get('cols')
            fig = px.parallel_coordinates(df, dimensions=cols, title="Parallel Coordinates")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'radar':
            cols = spec.get('cols')
            # Normalize data for radar chart
            df_normalized = df[cols].copy()
            for col in cols:
                if df_normalized[col].max() != df_normalized[col].min():
                    df_normalized[col] = (df_normalized[col] - df_normalized[col].min()) / (df_normalized[col].max() - df_normalized[col].min())
            fig = px.line_polar(df_normalized, r=cols[0], theta=cols[0], line_close=True, title="Radar Chart")
            for col in cols[1:]:
                fig.add_trace(go.Scatterpolar(
                    r=df_normalized[col],
                    theta=[col]*len(df_normalized),
                    fill='toself',
                    name=col
                ))
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'anomaly_preview' and _has_sklearn:
            cols = spec.get('cols')
            X = df[cols].dropna()
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            iso = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
            preds = iso.fit_predict(Xs)
            outliers = preds == -1
            proj_df = pd.DataFrame(Xs, columns=cols).reset_index(drop=True)
            # reduce dims for plotting
            if proj_df.shape[1] >= 2:
                pca = PCA(n_components=2)
                proj = pca.fit_transform(proj_df)
                pdf = pd.DataFrame(proj, columns=["x","y"])
                pdf["outlier"] = outliers
                fig = px.scatter(pdf, x="x", y="y", color="outlier", title="Anomaly preview (IsolationForest)")
                st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
            else:
                st.info("Not enough numeric dimensions for anomaly preview.")
        elif t == 'wordcloud' and _has_wordcloud:
            col = spec.get('col')
            text = " ".join(df[col].dropna().ast(str).values)
            wc = WordCloud(width=800, height=400).generate(text)
            buf = io.BytesIO()
            wc.to_image().save(buf, format="PNG")
            buf.seek(0)
            st.image(buf.read(), use_container_width=True, key=f"wordcloud_{col}_{uuid.uuid4().hex}")
        elif t == 'ngram':
            col = spec.get('col')
            text = " ".join(df[col].dropna().ast(str).values)
            tokens = text.split()
            ngrams = zip(*[tokens[i:] for i in range(2)])  # Bigrams
            ngram_counts = Counter([' '.join(gram) for gram in ngrams])
            top_ngrams = ngram_counts.most_common(20)
            ngram_df = pd.DataFrame(top_ngrams, columns=['ngram', 'count'])
            fig = px.bar(ngram_df, x='count', y='ngram', orientation='h', title="Top Bigrams")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'sentiment' and _has_nltk:
            col = spec.get('col')
            try:
                nltk.data.find('sentiment/vader_lexicon.zip')
            except LookupError:
                nltk.download('vader_lexicon')
            from nltk.sentiment import SentimentIntensityAnalyzer
            sia = SentimentIntensityAnalyzer()
            sentiments = df[col].dropna().apply(lambda x: sia.polarity_scores(str(x)))
            sentiment_df = pd.DataFrame(list(sentiments))
            fig = px.histogram(sentiment_df, x='compound', nbins=20, title="Sentiment Distribution")
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'qq':
            col = spec.get('col')
            import scipy.stats as stats
            theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(df[col].dropna())))
            sample_quantiles = np.quantile(df[col].dropna(), np.linspace(0.01, 0.99, len(df[col].dropna())))
            fig = px.scatter(x=theoretical_quantiles, y=sample_quantiles, title=f"Q-Q Plot: {col}")
            fig.add_trace(go.Scatter(x=theoretical_quantiles, y=theoretical_quantiles, mode='lines', name='Theoretical'))
            fig.update_layout(xaxis_title='Theoretical Quantiles', yaxis_title='Sample Quantiles')
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        elif t == 'network' and _has_networkx:
            source_col = spec.get('source_col')
            target_col = spec.get('target_col')
            G = nx.from_pandas_edgelist(df, source=source_col, target=target_col)
            pos = nx.spring_layout(G)
            edge_traces = []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_trace = go.Scatter(
                    x=[x0, x1, None], y=[y0, y1, None],
                    line=dict(width=0.5, color='#888'),
                    hoverinfo='none',
                    mode='lines')
                edge_traces.append(edge_trace)
            node_x = []
            node_y = []
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)
            node_trace = go.Scatter(
                x=node_x, y=node_y,
                mode='markers',
                hoverinfo='text',
                marker=dict(
                    showscale=True,
                    colorscale='YlGnBu',
                    size=10,
                    colorbar=dict(thickness=15, title='Node Connections'),
                    line_width=2))
            fig = go.Figure(data=edge_traces + [node_trace],
                           layout=go.Layout(
                               title='Network Graph',
                               showlegend=False,
                               hovermode='closest',
                               margin=dict(b=20, l=5, r=5, t=40),
                               xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                               yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                           )
            st.plotly_chart(fig, use_container_width=container_width, key=chart_key)
        else:
            st.write("Unknown or unsupported spec", spec)
    except Exception as e:
        logger.exception("Plotly render failed: %s", e)
        st.error(f"Plotly render failed: {e}")

def render_bokeh_chart(spec: Dict[str,Any], df: pd.DataFrame):
    # Bokeh rendering done via wrapper that ensures unique keys
    try:
        from bokeh.plotting import figure
        from bokeh.models import ColumnDataSource
    except Exception:
        st.warning("Bokeh library not available in the environment.")
        return
    t = spec.get('type')
    try:
        if t == 'hist':
            c = spec['col']
            hist, edges = np.histogram(df[c].dropna(), bins=30)
            p = figure(title=f"Histogram of {c}", background_fill_color="#fafafa")
            p.quad(top=hist, bottom=0, left=edges[:-1], right=edges[1:])
            render_bokeh_in_streamlit(p, key=f"bokeh_hist_{c}_{uuid.uuid4().hex}")
        elif t == 'bar':
            c = spec['col']
            vc = df[c].value_counts().nlargest(30)
            p = figure(x_range=list(map(str, vc.index)), title=f"Counts for {c}", height=350)
            source = ColumnDataSource({'x': list(map(str, vc.index)), 'counts': vc.values})
            p.vbar(x='x', top='counts', width=0.9, source=source)
            render_bokeh_in_streamlit(p, key=f"bokeh_bar_{c}_{uuid.uuid4().hex}")
        elif t == 'scatter':
            x = spec['x']; y = spec['y']
            p = figure(title=f"{y} vs {x}", height=350)
            p.circle(df[x], df[y], size=5, alpha=0.6)
            render_bokeh_in_streamlit(p, key=f"bokeh_scatter_{x}_{y}_{uuid.uuid4().hex}")
        elif t == 'corr_heatmap':
            cols = spec.get('cols')
            cm = df[cols].corr()
            # use matplotlib to draw heatmap image and display
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6,5))
            sns.heatmap(cm, annot=True, ax=ax, cmap="RdBu_r")
            buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png"); plt.close(fig)
            buf.seek(0); st.image(buf.read(), use_container_width=True)
        else:
            st.write("Bokeh unsupported spec:", spec)
    except Exception as e:
        logger.exception("render_bokeh_chart failed: %s", e)
        st.error(f"Bokeh chart failed: {e}")

def render_holoviews(spec: Dict[str,Any], df: pd.DataFrame):
    if not _has_hv:
        st.info("HoloViews/HVPlot not installed.")
        return
    t = spec.get('type')
    try:
        if t in ('hist','box'):
            c = spec['col']
            hv_obj = df.hvplot.hist(c, bins=40, title=f"HV: {c}") if hasattr(df, 'hvplot') else hv.Histogram(np.histogram(df[c].dropna(), bins=40))
            bokeh_obj = hv.render(hv_obj, backend='bokeh')
            render_bokeh_in_streamlit(bokeh_obj, key=f"hv_{c}_{uuid.uuid4().hex}")
        elif t == 'scatter':
            x = spec['x']; y = spec['y']
            hv_obj = df.hvplot.scatter(x, y, title=f"{y} vs {x}", responsive=True)
            render_bokeh_in_streamlit(hv.render(hv_obj, backend='bokeh'), key=f"hv_scatter_{x}_{y}_{uuid.uuid4().hex}")
        elif t == 'timeseries':
            d = spec['date_col']; v = spec['value_col']
            agg = df.groupby(pd.Grouper(key=d, freq='M'))[v].mean().reset_index()
            hv_obj = agg.hvplot.line(d, v, title=f"{v} over time")
            render_bokeh_in_streamlit(hv.render(hv_obj, backend='bokeh'), key=f"hv_ts_{uuid.uuid4().hex}")
        else:
            st.write("HoloViews: unsupported spec", spec)
    except Exception as e:
        logger.exception("holoviews render failed: %s", e)
        st.error("HoloViews rendering failed: " + str(e))

def render_datashader(spec: Dict[str, Any], df: pd.DataFrame):
    """
    Datashader multi-type renderer.
    Supports: scatter/points, line, heatmap, raster.
    Histograms are routed to Plotly/Matplotlib above.
    """
    t = (spec.get("type") or "").lower()
    # HISTOGRAM is intentionally not datashader here (handled by Plotly/Matplotlib)
    if t == "hist":
        # route to Plotly hist for consistent UX
        return render_plotly_chart(spec, df)

    try:
        import datashader as ds
        import datashader.transfer_functions as tf
    except Exception:
        st.info("Datashader not installed. For large-dataset rasterization install datashader.")
        return

    try:
        width = int(spec.get("width", 900))
        height = int(spec.get("height", 400))
        cvs = ds.Canvas(plot_width=width, plot_height=height)
        img = None
        if t in ("scatter","points"):
            x = spec.get("x"); y = spec.get("y")
            if x is None or y is None:
                st.warning("Datashader scatter requires 'x' and 'y' in spec.")
                return
            agg = cvs.points(df, x, y, agg=ds.count())
            img = tf.shade(agg, how=spec.get("how", "eq_hist"))
        elif t == "line":
            x = spec.get("x"); y = spec.get("y")
            if x is None or y is None:
                st.warning("Datashader line requires 'x' and 'y' in spec.")
                return
            agg = cvs.line(df, x, y, agg=ds.count())
            img = tf.shade(agg, how=spec.get("how", "linear"))
        elif t == "heatmap":
            x = spec.get("x"); y = spec.get("y")
            agg = cvs.points(df, x, y, agg=ds.count())
            img = tf.shade(agg, cmap=spec.get("cmap", ["lightblue", "darkblue"]), how="log")
        elif t == "raster":
            arr = spec.get("array")
            if arr is None:
                st.warning("Datashader raster requires 'array' entry in spec.")
                return
            img = tf.shade(arr)
        else:
            st.warning(f"Unsupported datashader type: {t}")
            return

        try:
            pil = img.to_pil()
            st.image(pil, use_container_width=True, key=f"datashader_{t}_{uuid.uuid4().hex}")
        except Exception:
            st.write("Datashader rendered output but conversion to image failed for this environment.")
    except Exception as e:
        logger.exception("Datashader rendering failed: %s", e)
        st.error(f"Datashader rendering failed: {e}")

# ---------- SQLite helpers ----------
DB_PATH = Path("data_platform.db")
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            source TEXT,
            rows INTEGER,
            cols INTEGER,
            loaded_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS clean_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER,
            cleaned_at TEXT,
            rows INTEGER,
            cols INTEGER,
            report_json TEXT,
            table_name TEXT,
            FOREIGN KEY(dataset_id) REFERENCES datasets(id)
        )
    """)
    conn.commit()
    conn.close()
init_db()

def write_dataset_meta(name: str, source: str, rows:int, cols:int) -> int:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    now = dt.datetime.utcnow().isoformat()
    cur.execute("INSERT INTO datasets (name, source, rows, cols, loaded_at) VALUES (?, ?, ?, ?, ?)",
                (name, source, rows, cols, now))
    dataset_id = cur.lastrowid
    conn.commit(); conn.close()
    return dataset_id

def write_clean_run(dataset_id:int, rows:int, cols:int, report:Dict[str,Any], table_name:Optional[str]=None) -> int:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    now = dt.datetime.utcnow().isoformat()
    cur.execute("INSERT INTO clean_runs (dataset_id, cleaned_at, rows, cols, report_json, table_name) VALUES (?, ?, ?, ?, ?, ?)",
                (dataset_id, now, rows, cols, json.dumps(report), table_name or ""))
    run_id = cur.lastrowid
    conn.commit(); conn.close()
    return run_id

def fetch_previous_runs(limit:int=10) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    try:
        df = pd.read_sql(f"SELECT cr.id as run_id, d.name as dataset_name, d.source, cr.cleaned_at, cr.rows, cr.cols, cr.table_name FROM clean_runs cr LEFT JOIN datasets d ON cr.dataset_id = d.id ORDER BY cr.cleaned_at DESC LIMIT {limit}", conn)
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df

# ---------- PDF Report generation ----------
def generate_pdf_report(path: Path, summary: Dict[str,Any], chart_pngs: List[bytes]=None):
    if not _has_reportlab:
        txt_path = path.with_suffix(".txt")
        with open(str(txt_path), "w", encoding="utf-8") as f:
            f.write(json.dumps(summary, indent=2))
        return str(txt_path)
    try:
        c = canvas.Canvas(str(path), pagesize=letter)
        width, height = letter
        y = height - 50
        c.setFont("Helvetica-Bold", 14)
        c.drawString(40, y, "Data Quality Report")
        y -= 24
        c.setFont("Helvetica", 10)
        c.drawString(40, y, f"Generated: {dt.datetime.utcnow().isoformat()} UTC")
        y -= 18
        keys = ["rows","cols","total_missing","duplicates"]
        for k in keys:
            val = summary.get(k, summary.get(k.lower(), "N/A"))
            c.drawString(40, y, f"{k}: {val}")
            y -= 14
        y -= 6
        c.setFont("Helvetica-Bold", 12)
        c.drawString(40, y, "Remediation Suggestions:")
        y -= 16
        c.setFont("Helvetica", 10)
        for s in summary.get("remediation_suggestions", [])[:10]:
            c.drawString(48, y, "- " + (s if len(s) < 110 else s[:107] + "..."))
            y -= 12
            if y < 80:
                c.showPage(); y = height - 50
        if chart_pngs:
            for img_bytes in chart_pngs:
                try:
                    img = ImageReader(io.BytesIO(img_bytes))
                    c.drawImage(img, 40, y-200, width=500, height=200, preserveAspectRatio=True, mask='auto')
                    y -= 210
                    if y < 80:
                        c.showPage(); y = height - 50
                except Exception as e:
                    logger.exception("embedding image failed: %s", e)
        c.save()
        return str(path)
    except Exception as e:
        logger.exception("PDF generation failed: %s", e)
        return str(path.with_suffix(".txt"))

# ---------- Caching helpers ----------
@st.cache_data(ttl=300)
def cached_load_bytes_as_df(content: bytes, filename: str, file_type_hint: Optional[str]=None):
    return load_bytes_as_df(content, filename, file_type_hint)

@st.cache_data(ttl=300)
def cached_infer_and_cast(df: pd.DataFrame):
    return infer_and_cast(df)

@st.cache_data(ttl=300)
def cached_generate_chart_suggestions(df: pd.DataFrame):
    return generate_chart_suggestions(df)

# ---------- UI bits: KPI / top bar filters ----------
def render_top_filters(df: pd.DataFrame):
    # place filters in top-of-page horizontal bar
    st.subheader("Filters")
    col1, col2, col3, col4 = st.columns([2,2,2,2])
    selected_df = df
    # Date range filter if datetimes exist
    datetime_cols = df.select_dtypes(include='datetime').columns.tolist()
    with col1:
        if datetime_cols:
            dcol = st.selectbox("Date column (optional)", [None] + datetime_cols, key="top_date_col")
            if dcol:
                min_dt = df[dcol].min()
                max_dt = df[dcol].max()
                dr = st.date_input("Date range", value=(min_dt.date() if pd.notna(min_dt) else None, max_dt.date() if pd.notna(max_dt) else None), key="top_date_range")
                try:
                    start, end = dr
                    start_dt = pd.to_datetime(start)
                    end_dt = pd.to_datetime(end)
                    selected_df = selected_df[(selected_df[dcol] >= start_dt) & (selected_df[dcol] <= end_dt)]
                except Exception:
                    pass
    with col2:
        # quick free-text search across all columns
        q = st.text_input("Search (contains across all columns)", key="top_search")
        if q:
            mask = selected_df.astype(str).apply(lambda s: s.str.contains(q, case=False, na=False)).any(axis=1)
            selected_df = selected_df[mask]
    with col3:
        # choose one categorical column to filter by values
        cat_cols = selected_df.select_dtypes(include=['object','category']).columns.tolist()
        if cat_cols:
            ccol = st.selectbox("Categorical filter", [None] + cat_cols, key="top_cat_col")
            if ccol:
                opts = selected_df[ccol].dropna().unique().tolist()
                pick = st.multiselect("Values", opts[:500], key="top_cat_values")
                if pick:
                    selected_df = selected_df[selected_df[ccol].isin(pick)]
    with col4:
        # numeric range quick filter
        num_cols = selected_df.select_dtypes(include='number').columns.tolist()
        if num_cols:
            ncol = st.selectbox("Numeric filter", [None] + num_cols, key="top_num_col")
            if ncol:
                minv = float(selected_df[ncol].min())
                maxv = float(selected_df[ncol].max())
                rng = st.slider("Range", min_value=minv, max_value=maxv, value=(minv, maxv), key="top_num_range")
                selected_df = selected_df[(selected_df[ncol] >= rng[0]) & (selected_df[ncol] <= rng[1])]
    return selected_df

def render_kpis(df: pd.DataFrame):
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{df.shape[1]}")
    c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicates", f"{int(df.duplicated().sum()):,}")

# ---------- Theme management ----------
def apply_theme():
    """Apply light/blue earth theme to the app"""
    st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        background-color: #4f8bf9;
        color: white;
        border-radius: 4px;
        border: none;
        padding: 8px 16px;
    }
    .stButton>button:hover {
        background-color: #3a6dc8;
        color: white;
    }
    .css-1d391kg {
        background-color: #e6f7ff;
        border: 1px solid #91d5ff;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #e6f7ff;
        border-radius: 4px 4px 0px 0px;
        padding: 8px 16px;
    }
    </style>
    """, unsafe_allow_html=True)

# ---------- Main app ----------
def main():
    # Apply theme
    apply_theme()
    
    st.title("EarthMinds  Data Platform")
    
    # Sidebar with collapsible sections
    with st.sidebar:
        st.header("Source & Config")
        source_type = st.selectbox("Source", ["Upload File", "Local Path", "URL", "S3"])
        uploaded = None; path_input = ""; config_bytes = None
        if source_type == "Upload File":
            uploaded = st.file_uploader("Upload file", type=["csv","xlsx","json","parquet","pdf"])
        elif source_type == "Local Path":
            path_input = st.text_input("Local path", value="")
        elif source_type == "URL":
            path_input = st.text_input("HTTP URL", value="")
        elif source_type == "S3":
            path_input = st.text_input("S3 path (s3://bucket/key)", value="")

        domain = st.selectbox("Domain schema", ["generic","healthcare","banking","logistics"])
        
        # Collapsible advanced options
        with st.expander("Advanced Options"):
            st.markdown("### Upload optional YAML config (schema/impute/outlier rules)")
            cfg_upload = st.file_uploader("Optional YAML Config", type=["yaml","yml"])
            if cfg_upload:
                try:
                    config_bytes = cfg_upload.read()
                    user_cfg = yaml.safe_load(config_bytes)
                except Exception as e:
                    st.error("YAML parse error: " + str(e))
                    user_cfg = {}
            else:
                user_cfg = {}
            config = {
                "validation": user_cfg.get("validation", DOMAIN_SCHEMAS.get(domain, {})),
                "imputation": user_cfg.get("imputation", {"numeric":"median", "categorical":"most_frequent"}),
                "outlier_clipping": user_cfg.get("outlier_clipping", {"enabled":True, "multiplier":1.5}),
                "text_cleaning": user_cfg.get("text_cleaning", {"enabled":True})
            }

            st.divider()
            do_infer = st.checkbox("Infer & cast types", value=True)
            do_impute = st.checkbox("Impute missing values", value=True)
            do_clip = st.checkbox("Clip outliers", value=True)
            choose_charts = st.checkbox("Auto-generate charts", value=True)

        #st.divider()
        #st.markdown("**Logs**")
        #if st.button("Show Log Tail"):
            #st.text_area("Log tail", value=tail_log(200), height=300)
        #if st.button("Download Log"):
            #if LOG_FILE.exists():
                #with open(LOG_FILE, "rb") as f:
                    #st.download_button("Download log file", f, file_name="app.log")
            #else:
                #st.warning("No log file yet.")

    # Load action
    if st.sidebar.button("Load & Inspect"):
        try:
            if source_type == "Upload File" and uploaded is not None:
                content = uploaded.read(); filename = uploaded.name
            elif source_type in ("Local Path","URL","S3") and path_input:
                filename = Path(path_input).name
                if source_type == "Local Path":
                    with open(path_input, "rb") as f: content = f.read()
                elif source_type == "URL":
                    import requests
                    r = requests.get(path_input); r.raise_for_status(); content = r.content
                else:
                    content = read_from_s3(path_input)
            else:
                st.error("No file provided"); return
            with st.spinner("Loading dataset..."):
                df, meta = cached_load_bytes_as_df(content, filename)
                df = standardize_columns(df)
                if do_infer:
                    df = cached_infer_and_cast(df)
            st.session_state['df_raw'] = df
            st.session_state['meta'] = meta
            st.success(f"Loaded {meta.get('rows', len(df)):,} rows — {len(df.columns)} cols")
            try:
                dataset_id = write_dataset_meta(filename, meta.get('source',''), len(df), len(df.columns))
                st.session_state['dataset_id'] = dataset_id
            except Exception as e:
                logger.exception("write_dataset_meta failed: %s", e)
            logger.info("Loaded dataset %s rows=%d cols=%d", filename, len(df), len(df.columns))
        except Exception as e:
            logger.exception("Failed to load")
            st.error("Load failed: " + str(e))
            return

    df = st.session_state.get('df_raw')
    if df is None:
        st.info("No dataset loaded. Use the sidebar to upload or point to a data source.")
        return

    # Enhanced EDA Dashboard
    render_eda_dashboard(df)

    # Top filters + KPIs
    filtered_df = render_top_filters(df)
    render_kpis(filtered_df)

    # left preview / right metrics
    left, right = st.columns([2,1])
    with left:
        st.subheader("Data Preview (filtered)")
        st.dataframe(filtered_df.head(200))
    with right:
        st.subheader("Quality Metrics (filtered)")
        qm = {"rows": int(len(filtered_df)), "cols": int(filtered_df.shape[1]), "missing_values": int(filtered_df.isna().sum().sum()), "duplicates": int(filtered_df.duplicated().sum())}
        st.json(qm)
        st.markdown("**Column types**")
        st.json(filtered_df.dtypes.astype(str).to_dict())

    st.divider()
    st.header("Validation")
    schema_rules = config.get("validation", {})
    if st.button("Run Validation"):
        try:
            if _has_pandera and schema_rules:
                issues = pandera_validate(filtered_df, schema_rules)
            else:
                issues = simple_schema_validate(filtered_df, schema_rules)
            if issues:
                st.warning("Validation reported issues")
                st.json(issues)
            else:
                st.success("Validation passed")
        except Exception as e:
            logger.exception("Validation error: %s", e)
            st.error("Validation failed: " + str(e))

    st.divider()
    st.header("Cleaning Pipeline")
    preserve_cols = st.multiselect("Columns to preserve from heavy transforms", list(filtered_df.columns))
    if st.button("Run Cleaning Pipeline"):
        with st.spinner("Running cleaning pipeline..."):
            work_df = filtered_df.copy()
            report = {"start_rows": len(work_df)}
            try:
                work_df = standardize_columns(work_df)
                if do_infer:
                    work_df = infer_and_cast(work_df)
                if do_impute:
                    work_df = impute_missing(work_df, config)
                if do_clip and config.get("outlier_clipping", {}).get("enabled", True):
                    work_df, outliers = clip_outliers(work_df, config.get("outlier_clipping", {}).get("multiplier",1.5))
                    report['outliers'] = outliers
                if config.get("text_cleaning", {}).get("enabled", True):
                    work_df = clean_text_columns(work_df)
                report["end_rows"]=len(work_df)
                report["missing_after"] = int(work_df.isna().sum().sum())
                st.session_state['df_clean']=work_df
                dsid = st.session_state.get("dataset_id")
                table_name = None
                if dsid:
                    try:
                        # assign a temporary table name (will be updated on Save)
                        run_id_temp = int(dt.datetime.utcnow().timestamp())
                        table_name = f"clean_{dsid}_{run_id_temp}"
                        run_id = write_clean_run(dsid, len(work_df), len(work_df.columns), report, table_name=table_name)
                        report["run_id"] = run_id
                        report["table_name"] = table_name
                    except Exception as e:
                        logger.exception("write_clean_run failed: %s", e)
                st.session_state['clean_report'] = report
                st.success("Cleaning complete")
                logger.info("Cleaning complete rows=%d cols=%d", len(work_df), len(work_df.columns))
            except Exception as e:
                logger.exception("Cleaning failed: %s", e)
                st.error("Cleaning failed: " + str(e))

    df_clean = st.session_state.get('df_clean')
    if df_clean is None:
        st.info("Run cleaning pipeline to produce cleaned dataset and report.")
        return

    st.subheader("Cleaned Preview")
    st.dataframe(df_clean.head(200))
    st.json(st.session_state.get("clean_report", {}))
    st.divider()

    st.header("Data Quality Summary & Remediation")
    dq = generate_data_quality_summary(df_clean)
    st.json(dq)
    if st.button("Download DQ summary (JSON)"):
        st.download_button("Download", json.dumps(dq, indent=2).encode("utf-8"), file_name="dq_summary.json")
    st.markdown("**Remediation Suggestions:**")
    for s in dq.get("remediation_suggestions", []):
        st.write("- " + s)

    st.divider()
    st.header("Auto EDA — Multi-backend")
    specs = cached_generate_chart_suggestions(df_clean)
    if choose_charts:
        # orchestration area with two-column layout for charts
        for i, spec in enumerate(specs):
            if i > 20: break
            left_col, right_col = st.columns([1,1])
            with left_col:
                st.markdown(f"**Chart {i+1}: {spec.get('type')}**")
                # primary renderer: Plotly
                try:
                    render_plotly_chart(spec, df_clean)
                except Exception as e:
                    logger.exception("plotly primary render failed: %s", e)
                    st.write("Plotly primary render failed:", e)
            with right_col:
                #alternative renderers Bokeh/HoloViews/Datashader
                tabs = st.tabs(["Bokeh","HoloViews","Datashader"])
                with tabs[0]:
                    render_bokeh_chart(spec, df_clean)
                with tabs[1]:
                    render_holoviews(spec, df_clean)
                with tabs[2]:
                    render_datashader(spec, df_clean)

    st.divider()
    st.header("Export & Persistence")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Save cleaned to SQLite"):
            dsid = st.session_state.get("dataset_id")
            if not dsid:
                try:
                    dsid = write_dataset_meta("uploaded_dataset", st.session_state.get("meta", {}).get("source",""), len(df_clean), len(df_clean.columns))
                    st.session_state["dataset_id"] = dsid
                except Exception as e:
                    logger.exception("write_dataset_meta failed: %s", e)
            run_id = st.session_state.get("clean_report", {}).get("run_id", int(dt.datetime.utcnow().timestamp()))
            table_name = f"clean_{dsid}_{run_id}"
            try:
                conn = sqlite3.connect(DB_PATH)
                df_clean.to_sql(table_name, conn, if_exists="replace", index=False)
                conn.close()
                # update last clean_run row's table_name (if exists)
                try:
                    conn = sqlite3.connect(DB_PATH)
                    cur = conn.cursor()
                    cur.execute("UPDATE clean_runs SET table_name = ? WHERE id = ?", (table_name, st.session_state.get("clean_report",{}).get("run_id", run_id)))
                    conn.commit(); conn.close()
                except Exception:
                    pass
                st.success(f"Saved to sqlite table {table_name}")
                logger.info("Saved cleaned df to sqlite table %s", table_name)
            except Exception as e:
                logger.exception("Saving to sqlite failed: %s", e)
                st.error("Saving to sqlite failed: " + str(e))

    with col2:
        if st.button("Download clean CSV"):
            to_download = df_clean.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", to_download, file_name="cleaned.csv")
    with col3:
        if st.button("Download PDF Report"):
            pngs = []
            chart_specs_for_pdf = specs[:3]
            for s in chart_specs_for_pdf:
                try:
                    if _has_plotly and s.get("type") in ("hist","box","scatter","bar","timeseries","corr_heatmap"):
                        fig = None
                        t = s.get("type")
                        if t == "hist":
                            fig = px.histogram(df_clean, x=s['col'], nbins=40)
                        elif t == "box":
                            fig = px.box(df_clean, y=s['col'])
                        elif t == "scatter":
                            fig = px.scatter(df_clean, x=s['x'], y=s['y'])
                        elif t == "bar":
                            vc = df_clean[s['col']].value_counts().reset_index()
                            vc.columns = [s['col'], 'count']
                            fig = px.bar(vc, x=s['col'], y='count')
                        elif t == "timeseries":
                            agg = df_clean.groupby(pd.Grouper(key=s['date_col'], freq='M'))[s['value_col']].mean().reset_index()
                            fig = px.line(agg, x=s['date_col'], y=s['value_col'])
                        elif t == "corr_heatmap":
                            cols = s.get('cols')
                            cm = df_clean[cols].corr()
                            fig = px.imshow(cm, text_auto=True, title="Correlation heatmap")
                        if fig is not None:
                            try:
                                img_bytes = fig.to_image(format="png", scale=2)
                                pngs.append(img_bytes)
                            except Exception as e:
                                logger.exception("Plotly to_image failed: %s", e)
                except Exception as e:
                    logger.exception("chart to png failed: %s", e)
            out_pdf = Path(tempfile.gettempdir()) / f"dq_report_{int(dt.datetime.utcnow().timestamp())}.pdf"
            pdf_path = generate_pdf_report(out_pdf, dq, chart_pngs=pngs)
            if Path(pdf_path).exists():
                with open(pdf_path, "rb") as f:
                    st.download_button("Download generated PDF", f, file_name=Path(pdf_path).name)
            else:
                st.warning("PDF generation did not produce a file. Check logs.")

    st.divider()
    st.header("EarthMinds Data Platform")
    runs_df = fetch_previous_runs(limit=25)
    if not runs_df.empty:
        st.dataframe(runs_df)
        if st.button("Show last saved table preview"):
            # preview last table if present
            last = runs_df.iloc[0]
            tbl = last.get("table_name")
            if tbl:
                try:
                    conn = sqlite3.connect(DB_PATH)
                    preview = pd.read_sql(f"SELECT * FROM {tbl} LIMIT 10", conn)
                    conn.close()
                    st.subheader(f"Preview of table {tbl}")
                    st.dataframe(preview)
                except Exception as e:
                    st.error("Failed to preview table: " + str(e))

    #st.divider()
    #st.header("Logs")
    #st.text_area("App log (tail)", value=tail_log(300), height=300)
    #if st.button("Refresh log"):
        #st.rerun()
        
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.exception("Uncaught exception in main: %s", e)
        raise