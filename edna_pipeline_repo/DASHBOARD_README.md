# 🧬 eDNA AI Pipeline Dashboard

An interactive web interface for environmental DNA sequence analysis using AI-powered methods.

## 🚀 Quick Start

1. **Start the Dashboard:**
   ```bash
   python start_dashboard.py
   ```
   
2. **Open your browser to:** http://localhost:8501

3. **Upload FASTQ files and analyze!**

## 📋 Features

### 🏠 Home Page
- Overview of eDNA analysis and AI pipeline
- Pipeline workflow explanation
- Status of current results

### 📤 Upload & Analyze
- **File Upload:** Support for `.fastq`, `.fq`, `.fastq.gz`, `.fq.gz` files
- **Multiple Files:** Upload multiple FASTQ files at once
- **Real-time Analysis:** Watch the pipeline progress in real-time
- **Custom Parameters:** Adjust quality thresholds, k-mer sizes, and sequence lengths

### 📊 View Results
- **Summary Metrics:** Total sequences, annotation rates, species counts
- **Interactive Charts:** Pie charts, bar charts, abundance plots
- **Data Tables:** Detailed taxonomic annotations and abundance data
- **Download Options:** Export results as JSON/CSV files

### 📈 Advanced Analytics
- **Diversity Metrics:** Shannon diversity, species richness calculations
- **Quality Assessment:** Gauge charts for annotation and cluster quality
- **Method Comparison:** Analysis of different annotation methods used
- **Smart Recommendations:** AI-powered suggestions for improving analysis

## 🛠️ Technical Details

### Supported File Formats
- FASTQ files (`.fastq`, `.fq`)
- Compressed FASTQ files (`.fastq.gz`, `.fq.gz`)
- Multiple files per analysis

### Analysis Pipeline
1. **Quality Control** - Remove low-quality sequences
2. **AI Embeddings** - Generate sequence representations using k-mers
3. **Smart Clustering** - Automatic species detection (UMAP + HDBSCAN)
4. **Taxonomic Annotation** - Intelligent species classification
5. **Abundance Analysis** - Quantitative abundance estimation
6. **Report Generation** - Interactive visualizations and summaries

### Performance
- **Real-time Processing:** See results as they're generated
- **Scalable:** Handles datasets from small samples to large environmental surveys
- **Fast:** Optimized AI algorithms for quick analysis
- **Memory Efficient:** Streaming processing for large files

## 📊 Output Files

The dashboard generates several output files:

- `summary.json` - Complete analysis summary with metrics
- `abundance.csv` - Species abundance matrix
- `annotations.csv` - Detailed taxonomic classifications
- `clusters.csv` - Sequence clustering results
- `embeddings.npy` - AI-generated sequence embeddings

## 🔧 Advanced Configuration

### Analysis Parameters
- **Minimum/Maximum Sequence Length:** Filter sequences by length
- **Quality Threshold:** Phred score cutoff for quality filtering
- **K-mer Size:** Size of k-mers for embedding generation (3-8)

### Pipeline Settings
- **Clustering Algorithm:** UMAP + HDBSCAN for large datasets, K-means + PCA for small datasets
- **Embedding Method:** K-mer frequency vectors with TF-IDF normalization
- **Annotation Method:** Pattern-based taxonomic classification

## 🧪 Example Workflow

1. **Upload your FASTQ files** containing environmental DNA sequences
2. **Adjust parameters** if needed (defaults work well for most cases)
3. **Click "Start Analysis"** and watch the real-time progress
4. **Explore results** with interactive charts and tables
5. **Download results** for further analysis or reporting

## 🔬 Scientific Applications

- **Biodiversity Surveys:** Assess species diversity in environmental samples
- **Water Quality Monitoring:** Detect indicator species in aquatic environments
- **Conservation Biology:** Monitor endangered species presence
- **Ecological Research:** Study community composition and dynamics
- **Environmental Compliance:** Regulatory monitoring and reporting

## 💡 Tips for Best Results

- **Sample Quality:** Use high-quality, well-preserved environmental samples
- **Sequencing Depth:** Higher sequencing depth improves species detection
- **Multiple Samples:** Compare multiple sites or time points for better insights
- **Reference Databases:** Results improve with comprehensive taxonomic databases

## 🆘 Troubleshooting

### Common Issues:
- **Large Files:** For very large files, consider splitting them or using a more powerful machine
- **Low Annotation Rates:** May indicate novel species or incomplete reference databases
- **High Noise:** Adjust quality thresholds or clustering parameters

### Error Messages:
- **"Pipeline failed":** Check file format and quality
- **"Analysis timed out":** Try with smaller files or adjust timeout settings
- **"No results found":** Ensure analysis completed successfully

## 📚 Citation

If you use this dashboard in your research, please cite:
```
eDNA AI Pipeline Dashboard - An interactive web interface for environmental DNA analysis using artificial intelligence. 2025.
```

---

**Need help?** Check the tooltips in the dashboard interface or consult the pipeline documentation.
