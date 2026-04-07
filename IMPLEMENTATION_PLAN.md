# 🚀 DYSARTHRIA DETECTION - JOURNAL EXTENSION IMPLEMENTATION PLAN

**Project:** Data-Efficient Dysarthria Detection with Active Learning  
**Goal:** Transform notebook code into modular codebase + implement journal extensions  
**Timeline:** 8 weeks (detailed below)  
**Date:** April 7, 2026

---

## 📋 TABLE OF CONTENTS

1. [Current State Analysis](#1-current-state-analysis)
2. [Target Architecture](#2-target-architecture)
3. [Code Migration Strategy](#3-code-migration-strategy)
4. [Implementation Phases](#4-implementation-phases)
5. [Week-by-Week Plan](#5-week-by-week-plan)
6. [Testing Strategy](#6-testing-strategy)
7. [Deliverables](#7-deliverables)

---

## 1. CURRENT STATE ANALYSIS

### 1.1 Existing Assets

**✅ What You Have:**
```
hackathon/
├── Dysarthria_Detection_using_Active_Learning_The_Final.ipynb  (495 KB, 13 code cells)
├── features.pkl                                                 (29 MB - Kaggle features)
├── features_torgo.pkl                                          (108 MB - TORGO features)
├── best_baseline_model.joblib                                  (4 MB - trained model)
├── data_with_path.csv                                          (2.5 MB - labels)
├── requirements.txt                                            (17 lines)
├── COMPREHENSIVE_RESEARCH_REPORT.md                            (2346 lines)
└── venv/                                                       (Python 3.12 environment)
```

**📊 Notebook Code Analysis:**

| Cell | Lines | Purpose | Key Functions |
|------|-------|---------|---------------|
| 2 | 198 | Data loading & preprocessing | `ref_csv_wav_to_absolute()`, `map_to_int_label()` |
| 4 | 47 | Train/test split visualization | - |
| 6 | 104 | Feature extraction | `extract_acoustic_features_safe()`, `extract_wav2vec_features_safe()`, `build_features_dict_combined()` |
| 8 | 84 | Feature visualization | `pick_wav_min_duration()`, `visualize_features()` |
| 10 | 20 | Build X, y matrices | `build_xy()` (2 args) |
| 12 | 98 | Baseline model training | Multiple sklearn models |
| 14 | 29 | Uncertainty demo | Single sample entropy |
| 17 | 153 | Active learning (RF) | `build_xy()` (3 args), `active_learning_loop()` |
| 19 | 114 | Active learning (ANN) | `active_learning_loop()` (ANN version) |
| 21 | 105 | Generic AL loop | `active_learning_loop()` (generic) |
| 22 | 46 | Multi-model AL | Runs multiple models |
| 23-24 | 30 | Learning curves | Visualization |

**🔍 Code Issues Identified:**

1. **Function Duplication:**
   - `build_xy()` defined 3 times with different signatures
   - `active_learning_loop()` defined 3 times (RF, ANN, generic)

2. **Hard-coded Paths:**
   - `/content/data_with_path.csv` (Colab path)
   - Kaggle cache paths

3. **Missing Functionality:**
   - No TORGO/UA-Speech data loaders
   - Only entropy sampling (missing 3 other strategies)
   - No cross-dataset evaluation
   - No statistical validation (multi-seed)
   - No ablation study framework

4. **No Modularity:**
   - All code in notebook
   - No reusable modules
   - No configuration management

### 1.2 Dataset Status

**Kaggle Dataset:** ✅ Available
- Location: `~/.cache/kagglehub/datasets/poojag718/dysarthria-and-nondysarthria-speech-dataset/versions/3`
- Features cached: `features.pkl` (29 MB)
- Speakers: 11 (8 train, 3 test)
- Samples: 4,314 audio files

**TORGO Dataset:** ⚠️ Partially Available
- Features cached: `features_torgo.pkl` (108 MB)
- Need to verify: Raw audio files location
- Need to implement: Data loader

**UA-Speech Dataset:** ❌ Not Available
- Need to download
- Need to implement: Data loader
- Need to extract: Features

---

## 2. TARGET ARCHITECTURE

### 2.1 Folder Structure

```
dysarthria_detection/
│
├── data/                           # Raw data (gitignored)
│   ├── kaggle/
│   │   └── raw/                    # Kaggle dataset (auto-downloaded)
│   ├── torgo/
│   │   ├── raw/                    # TORGO dataset
│   │   └── metadata.csv
│   └── ua_speech/
│       ├── raw/                    # UA-Speech dataset
│       └── metadata.csv
│
├── features/                       # Cached features (gitignored)
│   ├── features_kaggle.pkl         # Existing
│   ├── features_torgo.pkl          # Existing
│   └── features_ua.pkl             # To be created
│
├── models/                         # Saved models (gitignored)
│   ├── best_baseline_model.joblib  # Existing
│   └── checkpoints/
│
├── src/                            # Source code (main package)
│   ├── __init__.py
│   ├── data_loader.py              # Dataset loading & preprocessing
│   ├── feature_extractor.py        # Feature extraction pipeline
│   ├── models.py                   # Model definitions
│   ├── active_learning.py          # Active learning loop
│   ├── uncertainty.py              # Uncertainty strategies
│   ├── evaluation.py               # Metrics & evaluation
│   └── utils.py                    # Helper functions
│
├── experiments/                    # Experiment scripts
│   ├── __init__.py
│   ├── exp1_baseline.py            # Phase 3: Baseline experiments
│   ├── exp2_active_learning.py     # Phase 4-5: AL comparison
│   ├── exp3_cross_dataset.py       # Phase 6: Cross-dataset validation
│   ├── exp4_ablation.py            # Phase 7: Ablation studies
│   └── exp5_statistical.py         # Phase 9: Statistical validation
│
├── results/                        # Experiment outputs (gitignored)
│   ├── tables/                     # CSV tables
│   ├── figures/                    # PNG/PDF plots
│   └── logs/                       # Experiment logs
│       ├── exp1_baseline.log
│       ├── exp2_active_learning.log
│       └── ...
│
├── notebooks/                      # Analysis notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   ├── 03_results_visualization.ipynb
│   └── 04_final_analysis.ipynb
│
├── config/                         # Configuration files
│   ├── __init__.py
│   ├── config.py                   # Config dataclass
│   ├── experiment_config.yaml      # Hyperparameters
│   └── paths.yaml                  # Data paths
│
├── tests/                          # Unit tests
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_feature_extractor.py
│   ├── test_models.py
│   └── test_active_learning.py
│
├── scripts/                        # Utility scripts
│   ├── download_datasets.sh        # Download TORGO/UA-Speech
│   ├── extract_features.py         # Batch feature extraction
│   ├── run_all_experiments.sh      # Run full pipeline
│   └── generate_report.py          # Compile results
│
├── docs/                           # Documentation
│   ├── API.md                      # API documentation
│   ├── EXPERIMENTS.md              # Experiment guide
│   └── RESULTS.md                  # Results summary
│
├── .gitignore
├── requirements.txt
├── setup.py                        # Package installation
├── README.md
└── LICENSE
```

### 2.2 Module Responsibilities

#### **src/data_loader.py**
```python
Classes:
  - DysarthriaDataset: Base dataset class
  - KaggleDataset: Kaggle-specific loader
  - TORGODataset: TORGO-specific loader
  - UASpeechDataset: UA-Speech-specific loader

Functions:
  - load_kaggle_data() → pd.DataFrame
  - load_torgo_data() → pd.DataFrame
  - load_ua_speech_data() → pd.DataFrame
  - create_speaker_split() → train_df, test_df
  - create_labeled_unlabeled_split() → labeled_df, unlabeled_df
```

#### **src/feature_extractor.py**
```python
Classes:
  - FeatureExtractor: Base class
  - AcousticFeatureExtractor: MFCC, Chroma, etc.
  - Wav2VecFeatureExtractor: Deep embeddings
  - HybridFeatureExtractor: Combined features

Functions:
  - extract_acoustic_features(audio, sr) → np.ndarray
  - extract_wav2vec_features(audio, sr) → np.ndarray
  - build_feature_cache(df, cache_path) → dict
  - load_feature_cache(cache_path) → dict
```

#### **src/models.py**
```python
Classes:
  - BaseClassifier: Abstract base
  - RandomForestClassifier: Wrapper
  - XGBoostClassifier: Wrapper
  - ANNClassifier: Neural network
  - SVMClassifier: SVM wrapper

Functions:
  - train_model(X, y, model_type) → model
  - evaluate_model(model, X, y) → metrics_dict
  - save_model(model, path)
  - load_model(path) → model
```

#### **src/uncertainty.py**
```python
Functions:
  - entropy_sampling(probs) → uncertainties
  - least_confidence_sampling(probs) → uncertainties
  - margin_sampling(probs) → uncertainties
  - random_sampling(probs) → uncertainties
  - compute_calibration(y_true, y_pred_proba) → calibration_data
```

#### **src/active_learning.py**
```python
Classes:
  - ActiveLearner: Main AL class
  
Functions:
  - active_learning_loop(
      model, labeled_df, unlabeled_df, test_df,
      uncertainty_fn, n_iter, batch_size
    ) → results_dict
  - select_uncertain_samples(unlabeled_df, uncertainties, batch_size) → selected_df
  - update_labeled_pool(labeled_df, newly_labeled_df) → updated_df
```

#### **src/evaluation.py**
```python
Functions:
  - compute_metrics(y_true, y_pred) → dict
  - compute_confusion_matrix(y_true, y_pred) → np.ndarray
  - plot_learning_curve(accuracies, strategy_name) → fig
  - plot_confusion_matrix(cm, labels) → fig
  - generate_classification_report(y_true, y_pred) → str
  - save_results_table(results, path)
```

#### **src/utils.py**
```python
Functions:
  - set_all_seeds(seed)
  - create_directories(paths)
  - load_config(config_path) → dict
  - save_config(config, path)
  - setup_logger(name, log_file) → logger
```

---

## 3. CODE MIGRATION STRATEGY

### 3.1 Migration Mapping

**Notebook Cell → Target Module:**

| Notebook Cell | Lines | Target Module | Target Function/Class |
|---------------|-------|---------------|----------------------|
| Cell 2 (Data loading) | 198 | `data_loader.py` | `load_kaggle_data()`, `create_speaker_split()` |
| Cell 6 (Feature extraction) | 104 | `feature_extractor.py` | `AcousticFeatureExtractor`, `Wav2VecFeatureExtractor` |
| Cell 10 (Build X,y) | 20 | `data_loader.py` | `build_feature_matrix()` |
| Cell 12 (Baseline models) | 98 | `models.py` | `train_model()`, `evaluate_model()` |
| Cell 17 (AL loop) | 153 | `active_learning.py` | `active_learning_loop()` |
| Cell 21 (Generic AL) | 105 | `active_learning.py` | `ActiveLearner` class |
| Cell 14 (Uncertainty) | 29 | `uncertainty.py` | `entropy_sampling()` |

### 3.2 Refactoring Priorities

**Priority 1 (Week 1): Core Infrastructure**
- ✅ Create folder structure
- ✅ Setup `config/` with YAML files
- ✅ Implement `utils.py` (logging, seeds, etc.)
- ✅ Migrate `data_loader.py` (Kaggle only)
- ✅ Test data loading

**Priority 2 (Week 1-2): Feature Pipeline**
- ✅ Migrate `feature_extractor.py`
- ✅ Implement caching mechanism
- ✅ Test feature extraction
- ✅ Verify existing cache compatibility

**Priority 3 (Week 2): Model Infrastructure**
- ✅ Implement `models.py`
- ✅ Implement `evaluation.py`
- ✅ Test baseline training
- ✅ Verify reproducibility

**Priority 4 (Week 2-3): Active Learning Core**
- ✅ Implement all 4 uncertainty strategies in `uncertainty.py`
- ✅ Implement generic AL loop in `active_learning.py`
- ✅ Test AL loop with existing data
- ✅ Verify results match notebook

**Priority 5 (Week 3-4): New Datasets**
- ✅ Implement TORGO data loader
- ✅ Implement UA-Speech data loader
- ✅ Extract features for both datasets
- ✅ Test cross-dataset evaluation

**Priority 6 (Week 4-6): Experiments**
- ✅ Implement `exp1_baseline.py`
- ✅ Implement `exp2_active_learning.py`
- ✅ Implement `exp3_cross_dataset.py`
- ✅ Implement `exp4_ablation.py`
- ✅ Implement `exp5_statistical.py`

**Priority 7 (Week 6-7): Analysis & Visualization**
- ✅ Create analysis notebooks
- ✅ Generate all figures
- ✅ Generate all tables
- ✅ Statistical tests

**Priority 8 (Week 7-8): Documentation & Paper**
- ✅ Write API documentation
- ✅ Write experiment guide
- ✅ Compile results
- ✅ Write journal paper

---

## 4. IMPLEMENTATION PHASES

### Phase 1: Setup & Infrastructure (Week 1)

**Objectives:**
- Create modular codebase structure
- Implement configuration management
- Migrate data loading code
- Setup logging and utilities

**Tasks:**
1. Create folder structure
2. Implement `config/config.py` with dataclasses
3. Implement `src/utils.py`
4. Migrate notebook Cell 2 → `src/data_loader.py`
5. Write unit tests for data loading
6. Verify: Load Kaggle data, create splits

**Deliverables:**
- ✅ Folder structure created
- ✅ `config/experiment_config.yaml` with all hyperparameters
- ✅ `src/utils.py` with seed setting, logging
- ✅ `src/data_loader.py` with `KaggleDataset` class
- ✅ `tests/test_data_loader.py` passing

**Success Criteria:**
```python
# Should work:
from src.data_loader import load_kaggle_data, create_speaker_split

df = load_kaggle_data()
train_df, test_df = create_speaker_split(df, test_size=0.2, random_state=42)
assert len(train_df) == 3464
assert len(test_df) == 850
```

### Phase 2: Feature Pipeline (Week 1-2)

**Objectives:**
- Migrate feature extraction code
- Implement caching mechanism
- Ensure compatibility with existing caches

**Tasks:**
1. Migrate notebook Cell 6 → `src/feature_extractor.py`
2. Implement `AcousticFeatureExtractor` class
3. Implement `Wav2VecFeatureExtractor` class
4. Implement `HybridFeatureExtractor` class
5. Implement `build_feature_cache()` and `load_feature_cache()`
6. Test with existing `features.pkl`
7. Write unit tests

**Deliverables:**
- ✅ `src/feature_extractor.py` with 3 extractor classes
- ✅ Feature caching compatible with existing files
- ✅ `tests/test_feature_extractor.py` passing

**Success Criteria:**
```python
from src.feature_extractor import HybridFeatureExtractor, load_feature_cache

# Load existing cache
features_dict = load_feature_cache("features/features_kaggle.pkl")
assert len(features_dict) == 4314

# Extract new features
extractor = HybridFeatureExtractor()
audio, sr = librosa.load("path/to/audio.wav", sr=16000)
features = extractor.extract(audio, sr)
assert features.shape == (801,)  # 33 acoustic + 768 wav2vec
```

### Phase 3: Model Infrastructure (Week 2)

**Objectives:**
- Implement model wrappers
- Implement evaluation metrics
- Verify reproducibility

**Tasks:**
1. Migrate notebook Cell 12 → `src/models.py`
2. Implement model wrapper classes
3. Implement `src/evaluation.py`
4. Test baseline training
5. Compare with notebook results
6. Write unit tests

**Deliverables:**
- ✅ `src/models.py` with 5 model classes
- ✅ `src/evaluation.py` with metrics functions
- ✅ Results match notebook (±0.01 accuracy)

**Success Criteria:**
```python
from src.models import ANNClassifier
from src.evaluation import compute_metrics

model = ANNClassifier(hidden_layers=(128, 64), random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

metrics = compute_metrics(y_test, y_pred)
assert metrics['accuracy'] >= 0.97  # Should match notebook
```

### Phase 4: Active Learning Core (Week 2-3)

**Objectives:**
- Implement all 4 uncertainty strategies
- Implement generic AL loop
- Verify results match notebook

**Tasks:**
1. Implement `src/uncertainty.py` with 4 strategies
2. Migrate notebook Cells 17, 19, 21 → `src/active_learning.py`
3. Implement `ActiveLearner` class
4. Test AL loop with entropy sampling
5. Compare with notebook results
6. Write unit tests

**Deliverables:**
- ✅ `src/uncertainty.py` with 4 functions
- ✅ `src/active_learning.py` with `ActiveLearner` class
- ✅ AL results match notebook (±0.01 accuracy)

**Success Criteria:**
```python
from src.active_learning import ActiveLearner
from src.uncertainty import entropy_sampling

learner = ActiveLearner(
    model=model,
    uncertainty_fn=entropy_sampling,
    n_iter=25,
    batch_size=25
)

results = learner.run(labeled_df, unlabeled_df, test_df, features_dict)
assert results['peak_accuracy'] >= 0.99  # Should match notebook
```

### Phase 5: New Datasets (Week 3-4)

**Objectives:**
- Implement TORGO and UA-Speech data loaders
- Extract features for both datasets
- Test cross-dataset evaluation

**Tasks:**
1. Download TORGO dataset (if not available)
2. Download UA-Speech dataset
3. Implement `TORGODataset` class in `data_loader.py`
4. Implement `UASpeechDataset` class in `data_loader.py`
5. Extract features for TORGO (or verify existing cache)
6. Extract features for UA-Speech
7. Test cross-dataset evaluation

**Deliverables:**
- ✅ TORGO and UA-Speech datasets downloaded
- ✅ `features/features_torgo.pkl` (existing or new)
- ✅ `features/features_ua.pkl` (new)
- ✅ Cross-dataset evaluation working

**Success Criteria:**
```python
from src.data_loader import load_torgo_data, load_ua_speech_data

torgo_df = load_torgo_data()
ua_df = load_ua_speech_data()

# Should be able to evaluate
acc_torgo = model.score(X_test_torgo, y_test_torgo)
acc_ua = model.score(X_test_ua, y_test_ua)
print(f"TORGO: {acc_torgo:.4f}, UA-Speech: {acc_ua:.4f}")
```

### Phase 6: Experiments (Week 4-6)

**Objectives:**
- Implement all 5 experiment scripts
- Run baseline experiments
- Run active learning experiments
- Run cross-dataset experiments
- Run ablation studies
- Run statistical validation

**Tasks:**

**Week 4:**
1. Implement `experiments/exp1_baseline.py`
2. Run Experiment 1 (100% data, 30% data)
3. Generate baseline tables

**Week 5:**
2. Implement `experiments/exp2_active_learning.py`
3. Run Experiment 2 (4 AL strategies)
4. Generate learning curves
5. Implement `experiments/exp3_cross_dataset.py`
6. Run Experiment 3 (cross-dataset validation)

**Week 6:**
7. Implement `experiments/exp4_ablation.py`
8. Run Experiment 4 (feature ablation)
9. Implement `experiments/exp5_statistical.py`
10. Run Experiment 5 (multi-seed validation)

**Deliverables:**
- ✅ All 5 experiment scripts implemented
- ✅ All experiments completed
- ✅ Results saved to `results/`

**Success Criteria:**
- All experiments run without errors
- Results saved in structured format
- Logs generated for reproducibility

### Phase 7: Analysis & Visualization (Week 6-7)

**Objectives:**
- Create analysis notebooks
- Generate all figures
- Generate all tables
- Perform statistical tests

**Tasks:**
1. Create `notebooks/01_data_exploration.ipynb`
2. Create `notebooks/02_feature_analysis.ipynb`
3. Create `notebooks/03_results_visualization.ipynb`
4. Create `notebooks/04_final_analysis.ipynb`
5. Generate all figures (learning curves, confusion matrices, etc.)
6. Generate all tables (performance comparisons, ablation, etc.)
7. Perform statistical significance tests
8. Create summary report

**Deliverables:**
- ✅ 4 analysis notebooks
- ✅ All figures in `results/figures/`
- ✅ All tables in `results/tables/`
- ✅ Statistical test results

**Success Criteria:**
- All figures publication-ready (300 DPI)
- All tables in LaTeX-compatible format
- Statistical tests show significance (p < 0.05)

### Phase 8: Documentation & Paper (Week 7-8)

**Objectives:**
- Write comprehensive documentation
- Compile results into journal paper
- Prepare supplementary materials

**Tasks:**
1. Write `docs/API.md` (API documentation)
2. Write `docs/EXPERIMENTS.md` (experiment guide)
3. Write `docs/RESULTS.md` (results summary)
4. Update `README.md`
5. Compile results into journal paper
6. Prepare supplementary materials
7. Final review and submission

**Deliverables:**
- ✅ Complete documentation
- ✅ Journal paper draft
- ✅ Supplementary materials
- ✅ Code repository ready for release

---

## 5. WEEK-BY-WEEK PLAN

### Week 1: Infrastructure & Data Pipeline

**Monday-Tuesday:**
- Create folder structure
- Setup configuration system
- Implement `src/utils.py`
- Implement `src/data_loader.py` (Kaggle only)

**Wednesday-Thursday:**
- Implement `src/feature_extractor.py`
- Test with existing feature cache
- Verify compatibility

**Friday:**
- Write unit tests
- Documentation
- Code review

**Deliverables:**
- ✅ Core infrastructure ready
- ✅ Data loading working
- ✅ Feature extraction working

### Week 2: Models & Active Learning

**Monday-Tuesday:**
- Implement `src/models.py`
- Implement `src/evaluation.py`
- Test baseline training

**Wednesday-Thursday:**
- Implement `src/uncertainty.py` (4 strategies)
- Implement `src/active_learning.py`
- Test AL loop

**Friday:**
- Verify results match notebook
- Write unit tests
- Documentation

**Deliverables:**
- ✅ Model infrastructure ready
- ✅ Active learning working
- ✅ Results verified

### Week 3: New Datasets (Part 1)

**Monday-Tuesday:**
- Download/verify TORGO dataset
- Implement `TORGODataset` class
- Extract/verify TORGO features

**Wednesday-Thursday:**
- Download UA-Speech dataset
- Implement `UASpeechDataset` class
- Extract UA-Speech features

**Friday:**
- Test cross-dataset evaluation
- Documentation

**Deliverables:**
- ✅ TORGO dataset ready
- ✅ UA-Speech dataset ready
- ✅ Cross-dataset evaluation working

### Week 4: Baseline Experiments

**Monday-Tuesday:**
- Implement `experiments/exp1_baseline.py`
- Run 100% data experiments
- Run 30% data experiments

**Wednesday-Thursday:**
- Generate baseline tables
- Analyze results
- Debug issues

**Friday:**
- Documentation
- Results review

**Deliverables:**
- ✅ Baseline experiments complete
- ✅ Tables generated

### Week 5: Active Learning & Cross-Dataset Experiments

**Monday-Tuesday:**
- Implement `experiments/exp2_active_learning.py`
- Run 4 AL strategies
- Generate learning curves

**Wednesday-Thursday:**
- Implement `experiments/exp3_cross_dataset.py`
- Run cross-dataset validation
- Analyze domain shift

**Friday:**
- Generate comparison tables
- Results review

**Deliverables:**
- ✅ AL experiments complete
- ✅ Cross-dataset experiments complete

### Week 6: Ablation & Statistical Validation

**Monday-Tuesday:**
- Implement `experiments/exp4_ablation.py`
- Run feature ablation
- Run AL ablation

**Wednesday-Thursday:**
- Implement `experiments/exp5_statistical.py`
- Run multi-seed experiments (5 seeds)
- Perform statistical tests

**Friday:**
- Generate final tables
- Results compilation

**Deliverables:**
- ✅ Ablation studies complete
- ✅ Statistical validation complete

### Week 7: Analysis & Visualization

**Monday-Tuesday:**
- Create analysis notebooks
- Generate all figures

**Wednesday-Thursday:**
- Generate all tables
- Perform statistical tests
- Create summary report

**Friday:**
- Final review
- Documentation

**Deliverables:**
- ✅ All analysis complete
- ✅ All figures/tables ready

### Week 8: Paper Writing & Submission

**Monday-Wednesday:**
- Compile results into paper
- Write methods section
- Write results section
- Write discussion

**Thursday:**
- Prepare supplementary materials
- Final review
- Code cleanup

**Friday:**
- Submit to journal
- Release code repository

**Deliverables:**
- ✅ Journal paper submitted
- ✅ Code repository public

---

## 6. TESTING STRATEGY

### 6.1 Unit Tests

**Test Coverage Target:** 80%

**Test Files:**
```
tests/
├── test_data_loader.py
│   ├── test_load_kaggle_data()
│   ├── test_load_torgo_data()
│   ├── test_load_ua_speech_data()
│   ├── test_create_speaker_split()
│   └── test_create_labeled_unlabeled_split()
│
├── test_feature_extractor.py
│   ├── test_acoustic_features()
│   ├── test_wav2vec_features()
│   ├── test_hybrid_features()
│   ├── test_feature_caching()
│   └── test_cache_loading()
│
├── test_models.py
│   ├── test_random_forest()
│   ├── test_xgboost()
│   ├── test_ann()
│   ├── test_model_saving()
│   └── test_model_loading()
│
├── test_uncertainty.py
│   ├── test_entropy_sampling()
│   ├── test_least_confidence()
│   ├── test_margin_sampling()
│   └── test_random_sampling()
│
├── test_active_learning.py
│   ├── test_al_loop()
│   ├── test_sample_selection()
│   └── test_pool_update()
│
└── test_evaluation.py
    ├── test_compute_metrics()
    ├── test_confusion_matrix()
    └── test_classification_report()
```

### 6.2 Integration Tests

**Test Scenarios:**
1. End-to-end baseline training
2. End-to-end active learning loop
3. Cross-dataset evaluation
4. Feature extraction pipeline
5. Results saving/loading

### 6.3 Validation Tests

**Validation Checks:**
1. Results match notebook (±0.01 accuracy)
2. Reproducibility (same seed → same results)
3. Feature cache compatibility
4. Model checkpoint compatibility

---

## 7. DELIVERABLES

### 7.1 Code Deliverables

**Week 1-2:**
- ✅ Modular codebase structure
- ✅ Core infrastructure (`utils`, `config`)
- ✅ Data loading module
- ✅ Feature extraction module
- ✅ Model infrastructure
- ✅ Active learning core

**Week 3-4:**
- ✅ TORGO data loader
- ✅ UA-Speech data loader
- ✅ Feature caches for all datasets
- ✅ Baseline experiment script

**Week 5-6:**
- ✅ Active learning experiment script
- ✅ Cross-dataset experiment script
- ✅ Ablation experiment script
- ✅ Statistical validation script

**Week 7-8:**
- ✅ Analysis notebooks
- ✅ Documentation
- ✅ Journal paper

### 7.2 Data Deliverables

**Feature Caches:**
- ✅ `features/features_kaggle.pkl` (existing, 29 MB)
- ✅ `features/features_torgo.pkl` (existing, 108 MB)
- ⏳ `features/features_ua.pkl` (to be created)

**Model Checkpoints:**
- ✅ `models/best_baseline_model.joblib` (existing, 4 MB)
- ⏳ `models/best_al_model.joblib` (to be created)
- ⏳ `models/checkpoints/` (to be created)

### 7.3 Results Deliverables

**Tables (15+):**
1. Baseline model comparison (100% data)
2. Baseline model comparison (30% data)
3. AL strategy comparison (Kaggle)
4. Cross-dataset performance (TORGO)
5. Cross-dataset performance (UA-Speech)
6. Feature ablation results
7. AL ablation results
8. Statistical robustness (5 seeds)
9. Entropy distribution analysis
10. Label efficiency comparison
11. Domain shift analysis
12. Speaker-wise performance
13. Gender-based performance
14. Utterance length analysis
15. Final summary table

**Figures (10+):**
1. Learning curves (4 strategies)
2. Confusion matrices (3 datasets)
3. Entropy distribution (correct vs incorrect)
4. Calibration curves
5. Feature importance plot
6. Cross-dataset comparison
7. Domain shift visualization
8. Statistical significance plot
9. Label efficiency plot
10. Final summary figure

### 7.4 Documentation Deliverables

**Code Documentation:**
- ✅ `README.md` (project overview)
- ✅ `docs/API.md` (API reference)
- ✅ `docs/EXPERIMENTS.md` (experiment guide)
- ✅ `docs/RESULTS.md` (results summary)

**Paper Deliverables:**
- ✅ Journal paper (10-12 pages)
- ✅ Supplementary materials
- ✅ Code repository (GitHub)

---

## 8. RISK MITIGATION

### 8.1 Potential Risks

| Risk | Impact | Probability | Mitigation |
|------|--------|-------------|------------|
| TORGO/UA-Speech download issues | High | Medium | Use alternative sources, contact authors |
| Feature extraction too slow | Medium | Low | Use GPU, batch processing, caching |
| Results don't match notebook | High | Low | Careful migration, unit tests, validation |
| Experiments take too long | Medium | Medium | Prioritize key experiments, use smaller subsets |
| Code bugs in AL loop | High | Medium | Extensive testing, validation against notebook |
| Statistical tests fail | Medium | Low | Check assumptions, use non-parametric tests |

### 8.2 Contingency Plans

**If TORGO/UA-Speech unavailable:**
- Use only Kaggle dataset with synthetic domain shift
- Create train/test splits from different speakers
- Simulate domain shift with augmentation

**If experiments too slow:**
- Reduce number of iterations (25 → 15)
- Reduce number of seeds (5 → 3)
- Use smaller batch sizes
- Parallelize experiments

**If results don't match:**
- Debug step-by-step
- Compare intermediate outputs
- Check random seeds
- Verify data preprocessing

---

## 9. SUCCESS METRICS

### 9.1 Code Quality Metrics

- ✅ Test coverage ≥ 80%
- ✅ All unit tests passing
- ✅ Code follows PEP 8
- ✅ Documentation complete
- ✅ No hard-coded paths

### 9.2 Experiment Metrics

- ✅ Baseline accuracy ≥ 95% (Kaggle)
- ✅ AL peak accuracy ≥ 99% (Kaggle)
- ✅ Cross-dataset accuracy ≥ 85% (TORGO/UA)
- ✅ Label reduction ≥ 40%
- ✅ Statistical significance (p < 0.05)

### 9.3 Paper Metrics

- ✅ All experiments complete
- ✅ All figures/tables generated
- ✅ Paper submitted to journal
- ✅ Code repository public

---

## 10. NEXT STEPS

### Immediate Actions (This Week):

1. **Review this plan** with advisor/team
2. **Create folder structure** (run setup script)
3. **Start Week 1 tasks** (infrastructure)
4. **Setup version control** (git)
5. **Create project board** (track progress)

### Questions to Resolve:

1. Do you have access to TORGO dataset? If not, how to obtain?
2. Do you have access to UA-Speech dataset? If not, how to obtain?
3. What is the target journal? (affects paper format)
4. Any specific experiments to prioritize?
5. Any computational resource constraints?

---

**END OF IMPLEMENTATION PLAN**

---

## APPENDIX A: Quick Start Commands

```bash
# 1. Create folder structure
python scripts/setup_project.py

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run tests
pytest tests/ -v

# 4. Extract features (if needed)
python scripts/extract_features.py --dataset kaggle
python scripts/extract_features.py --dataset torgo
python scripts/extract_features.py --dataset ua_speech

# 5. Run baseline experiments
python experiments/exp1_baseline.py

# 6. Run active learning experiments
python experiments/exp2_active_learning.py

# 7. Run all experiments
bash scripts/run_all_experiments.sh

# 8. Generate report
python scripts/generate_report.py
```

## APPENDIX B: Configuration Example

```yaml
# config/experiment_config.yaml
data:
  kaggle:
    path: "data/kaggle/raw"
    cache: "features/features_kaggle.pkl"
  torgo:
    path: "data/torgo/raw"
    cache: "features/features_torgo.pkl"
  ua_speech:
    path: "data/ua_speech/raw"
    cache: "features/features_ua.pkl"

splits:
  train_test_ratio: 0.8
  labeled_unlabeled_ratio: 0.3
  random_seed: 42

features:
  acoustic:
    n_mfcc: 13
    n_chroma: 12
    n_spectral_contrast: 7
  wav2vec:
    model: "facebook/wav2vec2-base"
    pooling: "mean"

models:
  random_forest:
    n_estimators: 200
    random_state: 42
  xgboost:
    n_estimators: 300
    learning_rate: 0.05
    max_depth: 6
  ann:
    hidden_layers: [128, 64]
    dropout: 0.3
    max_iter: 500

active_learning:
  n_iterations: 25
  batch_size: 25
  strategies: ["entropy", "least_confidence", "margin", "random"]

experiments:
  seeds: [42, 123, 456, 789, 1011]
  n_seeds: 5
```
