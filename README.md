# Dysarthria Detection with Active Learning

**Journal Extension:** Data-Efficient Dysarthria Detection using Entropy-Guided Active Learning with Hybrid Acoustic and Deep Self-Supervised Features

## 📋 Overview

This repository contains a modular implementation of an active learning framework for dysarthria detection, extending our conference paper with:

- **Cross-dataset generalization** (TORGO, UA-Speech)
- **Multiple uncertainty strategies** (Entropy, Least Confidence, Margin, Random)
- **Ablation studies** (Acoustic-only, Wav2Vec-only, Hybrid)
- **Statistical validation** (Multi-seed experiments)
- **Comprehensive analysis** (Uncertainty distribution, calibration curves)

## 🏗️ Project Structure

```
dysarthria_detection/
├── data/                           # Raw datasets (gitignored)
│   ├── kaggle/
│   ├── torgo/
│   └── ua_speech/
├── features/                       # Cached features (gitignored)
│   ├── features_kaggle.pkl
│   ├── features_torgo.pkl
│   └── features_ua.pkl
├── models/                         # Saved models (gitignored)
│   └── checkpoints/
├── src/                            # Source code
│   ├── data_loader.py              # Dataset loading
│   ├── feature_extractor.py        # Feature extraction
│   ├── models.py                   # Classifiers
│   ├── active_learning.py          # AL loop
│   ├── uncertainty.py              # Uncertainty strategies
│   ├── evaluation.py               # Metrics
│   └── utils.py                    # Utilities
├── experiments/                    # Experiment scripts
│   ├── exp1_baseline.py
│   ├── exp2_active_learning.py
│   ├── exp3_cross_dataset.py
│   ├── exp4_ablation.py
│   └── exp5_statistical.py
├── results/                        # Outputs (gitignored)
│   ├── tables/
│   ├── figures/
│   └── logs/
├── notebooks/                      # Analysis notebooks
├── config/                         # Configuration
│   ├── config.py
│   └── experiment_config.yaml
├── tests/                          # Unit tests
├── scripts/                        # Utility scripts
└── docs/                           # Documentation
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
cd /Users/vishwasyeleshwaram/Desktop/Projects/hackathon

# Create virtual environment (if not exists)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify Setup

```bash
# Test configuration loading
python config/config.py

# Test utilities
python src/utils.py

# Test data loading
python src/data_loader.py

# Test feature extraction
python src/feature_extractor.py

# Test uncertainty strategies
python src/uncertainty.py
```

### 3. Run Experiments

```bash
# Baseline experiments
python experiments/exp1_baseline.py

# Active learning experiments
python experiments/exp2_active_learning.py

# Cross-dataset validation
python experiments/exp3_cross_dataset.py

# Ablation studies
python experiments/exp4_ablation.py

# Statistical validation
python experiments/exp5_statistical.py
```

## 📊 Current Status

### ✅ Completed (Conference Paper)

- [x] Kaggle dataset loading
- [x] Feature extraction (Acoustic + Wav2Vec2)
- [x] Baseline model training
- [x] Entropy-based active learning
- [x] Initial results (97% → 99% accuracy)

### 🔄 In Progress (Journal Extension)

#### Week 1: Infrastructure ✅
- [x] Modular codebase structure
- [x] Configuration management
- [x] Data loading module
- [x] Feature extraction module
- [x] Uncertainty strategies module
- [x] Utilities module

#### Week 1-2: Core Implementation ⏳
- [ ] Models module (`src/models.py`)
- [ ] Active learning module (`src/active_learning.py`)
- [ ] Evaluation module (`src/evaluation.py`)
- [ ] Unit tests

#### Week 3-4: New Datasets ⏳
- [ ] TORGO data loader
- [ ] UA-Speech data loader
- [ ] Feature extraction for TORGO/UA-Speech
- [ ] Cross-dataset evaluation

#### Week 4-6: Experiments ⏳
- [ ] Baseline experiments (exp1)
- [ ] Active learning comparison (exp2)
- [ ] Cross-dataset validation (exp3)
- [ ] Ablation studies (exp4)
- [ ] Statistical validation (exp5)

#### Week 6-7: Analysis ⏳
- [ ] Analysis notebooks
- [ ] Figure generation
- [ ] Table generation
- [ ] Statistical tests

#### Week 7-8: Paper ⏳
- [ ] Results compilation
- [ ] Paper writing
- [ ] Supplementary materials
- [ ] Submission

## 📝 Configuration

All experiment parameters are in `config/experiment_config.yaml`:

```yaml
data:
  kaggle:
    csv_path: "data_with_path.csv"
    cache_path: "features/features_kaggle.pkl"

splits:
  train_test_ratio: 0.8
  labeled_ratio: 0.3
  random_seed: 42

features:
  acoustic:
    n_mfcc: 13
    n_chroma: 12
  wav2vec:
    model_name: "facebook/wav2vec2-base"
    pooling: "mean"

active_learning:
  n_iterations: 25
  batch_size: 25
  strategies: ["entropy", "least_confidence", "margin", "random"]

experiments:
  seeds: [42, 123, 456, 789, 1011]
  n_seeds: 5
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_data_loader.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📚 Documentation

- **Implementation Plan:** `IMPLEMENTATION_PLAN.md` - Detailed 8-week plan
- **Research Report:** `COMPREHENSIVE_RESEARCH_REPORT.md` - Full research context
- **API Documentation:** `docs/API.md` - Module API reference
- **Experiment Guide:** `docs/EXPERIMENTS.md` - How to run experiments

## 🔬 Key Features

### 1. Data Loading
- Speaker-wise splits (no leakage)
- Labeled/unlabeled splits for AL
- Support for Kaggle, TORGO, UA-Speech

### 2. Feature Extraction
- **Acoustic:** MFCCs, Chroma, Spectral Contrast, ZCR
- **Deep:** Wav2Vec2 embeddings (768-dim)
- **Hybrid:** Concatenation (801-dim)
- Efficient caching

### 3. Uncertainty Strategies
- **Entropy Sampling:** H(p) = -Σ p log p
- **Least Confidence:** U(x) = 1 - max(p)
- **Margin Sampling:** U(x) = p₁ - p₂
- **Random Sampling:** Baseline

### 4. Active Learning
- Generic AL loop
- Multiple model support
- Batch selection
- Convergence monitoring

### 5. Evaluation
- Accuracy, Precision, Recall, F1
- Confusion matrices
- Learning curves
- Statistical significance tests

## 📈 Expected Results

| Experiment | Metric | Expected Value |
|------------|--------|----------------|
| Baseline (100%) | Accuracy | ≥ 95% |
| Baseline (30%) | Accuracy | ~85% |
| AL (Entropy) | Peak Accuracy | ≥ 99% |
| AL (Entropy) | Label Reduction | ~40% |
| Cross-dataset (TORGO) | Accuracy | ≥ 85% |
| Cross-dataset (UA) | Accuracy | ≥ 80% |

## 🤝 Contributing

This is a research project. For questions or collaboration:
- **Author:** Vishwas Yeleshwaram
- **Email:** [your-email]
- **Institution:** [your-institution]

## 📄 License

[Your License]

## 🙏 Acknowledgments

- Kaggle Dysarthria Dataset: [poojag718](https://www.kaggle.com/datasets/poojag718/dysarthria-and-nondysarthria-speech-dataset)
- TORGO Database: University of Toronto
- UA-Speech Database: University of Illinois
- Wav2Vec2: Facebook AI Research

## 📖 Citation

If you use this code, please cite:

```bibtex
@article{yeleshwaram2026dysarthria,
  title={Data-Efficient Dysarthria Detection using Entropy-Guided Active Learning with Hybrid Acoustic and Deep Self-Supervised Features},
  author={Yeleshwaram, Vishwas and Sayam, Sanjay and Reddy, Y C A Padmanabha and Pulabaigari, Viswanath},
  journal={[Journal Name]},
  year={2026}
}
```

## 🗺️ Roadmap

- [x] **Phase 1:** Infrastructure setup
- [ ] **Phase 2:** Core implementation
- [ ] **Phase 3:** New datasets
- [ ] **Phase 4:** Baseline experiments
- [ ] **Phase 5:** AL experiments
- [ ] **Phase 6:** Cross-dataset experiments
- [ ] **Phase 7:** Ablation studies
- [ ] **Phase 8:** Statistical validation
- [ ] **Phase 9:** Analysis & visualization
- [ ] **Phase 10:** Paper writing

---

**Last Updated:** April 7, 2026
