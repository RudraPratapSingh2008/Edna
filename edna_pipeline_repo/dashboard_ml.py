#!/usr/bin/env python3
"""
Enhanced eDNA Dashboard with Real Machine Learning
Real-time analysis using UMAP+HDBSCAN clustering for species discovery
"""

import streamlit as st
import time
import tempfile
import os
from Bio import SeqIO
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from src.edna_ai.fast_ml_pipeline import FastMLPipeline

# Page configuration
st.set_page_config(
    page_title="eDNA ML Analysis Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1f77b4;
    text-align: center;
    margin-bottom: 2rem;
}
.section-header {
    font-size: 1.5rem;
    color: #2e8b57;
    margin: 1rem 0;
}
.metric-card {
    background: linear-gradient(90deg, #e3f2fd 0%, #bbdefb 100%);
    padding: 1rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}
.species-card {
    background: linear-gradient(90deg, #f3e5f5 0%, #e1bee7 100%);
    padding: 1rem;
    border-radius: 0.5rem;
    margin: 0.5rem 0;
}
.stAlert > div {
    padding-top: 0.5rem;
    padding-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# Initialize ML pipeline
@st.cache_resource
def get_ml_pipeline():
    """Initialize the ML pipeline (cached for performance)"""
    return FastMLPipeline()

def main():
    # Header
    st.markdown('<h1 class="main-header">🧬 eDNA ML Analysis Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("**Real-time species identification using UMAP+HDBSCAN machine learning**")
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🔧 Analysis Settings")
        
        # ML Parameters
        with st.expander("🤖 ML Parameters", expanded=False):
            use_real_ml = st.checkbox("Use Real ML (UMAP+HDBSCAN)", value=True, 
                                    help="Uses real machine learning for clustering vs pattern matching")
            show_advanced = st.checkbox("Show Advanced Metrics", value=False)
            
        # File upload
        st.markdown("### 📁 Upload FASTQ Files")
        uploaded_files = st.file_uploader(
            "Choose FASTQ files",
            type=['fastq', 'fq', 'txt'],
            accept_multiple_files=True,
            help="Upload one or more FASTQ files for analysis"
        )
        
        # Example data button
        if st.button("🧪 Use Example Data"):
            st.session_state['use_example'] = True
    
    # Main content area
    if uploaded_files or st.session_state.get('use_example', False):
        
        # Process files
        sequences = []
        sequence_ids = []
        filenames = []
        
        if st.session_state.get('use_example', False):
            # Example sequences with different characteristics
            example_seqs = [
                ("Atlantic_Salmon_1", "ATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG"),
                ("Bass_1", "GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAG"),
                ("Trout_1", "CCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGGCCGG"),
                ("Unknown_1", "AAAAAAAATTTTTTTTCCCCCCCCGGGGGGGGAAAAAAAATTTTTTTTCCCCCCCCGGGGGGGGAAAAAAAATTTTTTTTCCCCCCCCGGGGGGGGAAAAAAAATTTTTTTTCCCCCCCCGGGGGGGGAAAAAAAATTTTTTTT"),
                ("Unknown_2", "TGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCA"),
                ("Carp_1", "AGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTAGCTTA"),
                ("Novel_Species", "ATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGCATGC")
            ]
            for seq_id, seq in example_seqs:
                sequence_ids.append(seq_id)
                sequences.append(seq)
                filenames.append("example_data.fastq")
        else:
            # Process uploaded files
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix='.fastq') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                try:
                    # Parse FASTQ file
                    for i, record in enumerate(SeqIO.parse(tmp_path, "fastq")):
                        if i >= 50:  # Limit for demo
                            break
                        sequence_ids.append(record.id)
                        sequences.append(str(record.seq))
                        filenames.append(uploaded_file.name)
                finally:
                    os.unlink(tmp_path)
        
        # Analysis section
        st.markdown('<h2 class="section-header">🔬 Analysis Results</h2>', unsafe_allow_html=True)
        
        if sequences:
            with st.spinner('🧬 Running ML analysis...'):
                # Get ML pipeline
                ml_pipeline = get_ml_pipeline()
                
                # Run analysis
                start_time = time.time()
                results = ml_pipeline.analyze_sequences(sequences, sequence_ids, filenames)
                analysis_time = time.time() - start_time
            
            # Display results
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>📊 Total Sequences</h3>
                    <h2>{results['summary']['total_sequences']}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>🎯 Clusters Found</h3>
                    <h2>{results['cluster_info']['n_clusters']}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>🐟 Species Detected</h3>
                    <h2>{results['summary']['species_detected']}</h2>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>⚡ Analysis Time</h3>
                    <h2>{analysis_time:.2f}s</h2>
                </div>
                """, unsafe_allow_html=True)
            
            # Tabs for different views
            tab1, tab2, tab3, tab4 = st.tabs(["📈 Cluster Visualization", "📊 Species Distribution", "📋 Detailed Results", "🔬 Advanced Metrics"])
            
            with tab1:
                st.markdown("### UMAP Embedding - Species Clusters")
                # Create UMAP visualization
                df = pd.DataFrame(results['sequence_results'])
                
                fig = px.scatter(
                    df, 
                    x='umap_x', 
                    y='umap_y',
                    color='common_name',
                    size='confidence',
                    hover_data=['sequence_id', 'cluster_id', 'novelty_score'],
                    title="UMAP Embedding - Species Clusters",
                    labels={'umap_x': 'UMAP Dimension 1', 'umap_y': 'UMAP Dimension 2'},
                    width=800,
                    height=600
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with tab2:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Species Distribution")
                    species_counts = results['species_counts']
                    fig_pie = px.pie(
                        values=list(species_counts.values()),
                        names=list(species_counts.keys()),
                        title="Species Distribution"
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col2:
                    st.markdown("### Confidence vs Novelty")
                    fig_conf = px.scatter(
                        df,
                        x='confidence',
                        y='novelty_score',
                        color='common_name',
                        title="Confidence vs Novelty Score",
                        labels={'confidence': 'Annotation Confidence', 'novelty_score': 'Novelty Score'}
                    )
                    st.plotly_chart(fig_conf, use_container_width=True)
            
            with tab3:
                st.markdown("### Detailed Sequence Results")
                
                # Create detailed results table
                display_df = df[['sequence_id', 'common_name', 'cluster_id', 'confidence', 'novelty_score', 'is_novel']].copy()
                display_df.columns = ['Sequence ID', 'Species', 'Cluster', 'Confidence', 'Novelty Score', 'Novel?']
                
                # Color coding for novel sequences
                def highlight_novel(val):
                    if val == True:
                        return 'background-color: #ffebee'
                    return ''
                
                styled_df = display_df.style.applymap(highlight_novel, subset=['Novel?'])
                st.dataframe(styled_df, use_container_width=True)
                
                # Download button
                csv = display_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name=f"edna_analysis_{int(time.time())}.csv",
                    mime="text/csv"
                )
            
            with tab4:
                if show_advanced:
                    st.markdown("### Advanced ML Metrics")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### Clustering Quality")
                        metrics = results['cluster_info']
                        st.metric("Silhouette Score", f"{metrics['silhouette_score']:.3f}")
                        st.metric("Calinski-Harabasz Score", f"{metrics['calinski_harabasz_score']:.1f}")
                    
                    with col2:
                        st.markdown("#### Summary Statistics")
                        summary = results['summary']
                        st.metric("Annotation Rate", f"{summary['annotation_rate']:.1%}")
                        st.metric("Novel Sequences", summary['n_novel_sequences'])
                        st.metric("Noise Points", results['cluster_info']['n_noise'])
                else:
                    st.info("Enable 'Show Advanced Metrics' in the sidebar to see detailed ML performance metrics.")
            
            # Success message
            st.success(f"✅ Analysis completed successfully! Processed {len(sequences)} sequences in {analysis_time:.2f} seconds using real machine learning.")
            
            if use_real_ml:
                st.info("🤖 **Real ML Active**: Using UMAP for dimensionality reduction and HDBSCAN for unsupervised clustering to discover species patterns.")
            
        else:
            st.warning("No sequences found in uploaded files. Please check your FASTQ format.")
    
    else:
        # Welcome screen
        st.markdown("""
        ### 🧬 Welcome to the eDNA ML Analysis Dashboard
        
        This dashboard uses **real machine learning** to analyze environmental DNA (eDNA) samples and identify aquatic species.
        
        #### 🚀 Features:
        - **UMAP + HDBSCAN**: Advanced unsupervised learning for species clustering
        - **Real-time Analysis**: Fast processing of FASTQ files
        - **Interactive Visualizations**: Explore results with interactive plots
        - **Species Discovery**: Identify known and novel species automatically
        - **Export Results**: Download analysis results as CSV
        
        #### 📁 Getting Started:
        1. Upload your FASTQ files using the sidebar
        2. Or click "Use Example Data" to see a demo
        3. Explore the results in the interactive tabs
        
        #### 🔬 The Science:
        - **K-mer Features**: Extracts sequence patterns (4-6 mers) = 5,376 features
        - **UMAP**: Dimensionality reduction for visualization
        - **HDBSCAN**: Density-based clustering for species discovery
        - **Novelty Detection**: Identifies potentially new species
        """)
        
        # Show example results preview
        st.markdown("### 📊 Preview: Example Analysis Results")
        
        # Create example visualization
        example_data = {
            'Species': ['Atlantic Salmon', 'Bass', 'Trout', 'Unknown', 'Carp'],
            'Count': [15, 12, 8, 5, 3],
            'Confidence': [0.95, 0.92, 0.88, 0.45, 0.78]
        }
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_example = px.bar(
                x=example_data['Species'],
                y=example_data['Count'],
                title="Example: Species Detection",
                labels={'x': 'Species', 'y': 'Sequence Count'}
            )
            st.plotly_chart(fig_example, use_container_width=True)
        
        with col2:
            fig_conf = px.bar(
                x=example_data['Species'],
                y=example_data['Confidence'],
                title="Example: Confidence Scores",
                labels={'x': 'Species', 'y': 'Confidence'}
            )
            st.plotly_chart(fig_conf, use_container_width=True)

if __name__ == "__main__":
    main()
