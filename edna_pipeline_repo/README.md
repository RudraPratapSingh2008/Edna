# AI-Driven Deep-Sea eDNA Pipeline

A production-ready machine learning pipeline for analyzing environmental DNA (eDNA) from deep-sea samples, optimized for novelty detection and ecosystem analysis.

## Features

- **Quality Control & Denoising**: FASTQ processing, trimming, chimera removal
- **AI-Powered Embeddings**: Self-supervised sequence representations using autoencoders and k-mer features
- **Unsupervised Discovery**: UMAP reduction + HDBSCAN clustering for novel taxa detection
- **Smart Annotation Cascade**: k-mer → Naive Bayes → FAISS nearest-neighbor → Unknown
- **Novelty Detection**: Reconstruction error and distance-based scoring
- **Ecological Analysis**: Co-occurrence networks, diversity metrics, compositional analysis
- **Interactive Dashboard**: Real-time visualization with Plotly Dash
- **Reproducible Pipeline**: Snakemake workflow with Docker support

## Data Flow

```
FASTQ → QC → Denoise → ASVs → Embeddings → Clustering → Annotation
                                    ↓
Dashboard ← Reports ← Ecology ← Abundance ← Diversity
```

## Quick Start

### 1. Environment Setup

```bash
# Create virtual environment (if not already created)
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On Unix/Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install torch torchvision
pip install snakemake jupyterlab seaborn python-louvain

# Install the package in development mode
pip install -e .
```

### 2. Verify Installation

```python
# Test imports
python -c "import edna_ai; print('✅ Installation successful!')"
```

### 3. Run Pipeline

```bash
# Run pipeline
cd pipeline && snakemake -c all

# CLI usage (when implemented)
python -m edna_ai.cli --help
```

### 4. Development

```bash
# Start Jupyter Lab for interactive development
jupyter lab

# Run tests
pytest
```

## Annotation Cascade

1. **Exact k-mer matching** against reference database
2. **Naive Bayes classifier** for common taxa
3. **FAISS embedding similarity** search
4. **Unknown** classification for novel sequences

## Docker Usage

```bash
make docker
docker run -v $(pwd)/data:/app/data edna-ai:latest
```
