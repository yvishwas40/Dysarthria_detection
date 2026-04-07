# 🚀 Getting Started Guide

Welcome to the Dysarthria Detection project! This guide will help you get started with the modular codebase.

## 📋 What Has Been Done

### ✅ Completed Infrastructure (Week 1 - Day 1)

1. **Folder Structure** - Complete modular organization
2. **Configuration System** - YAML-based config management
3. **Core Modules Implemented:**
   - `src/utils.py` - Utilities (seed setting, logging, etc.)
   - `src/data_loader.py` - Dataset loading (Kaggle, TORGO, UA-Speech)
   - `src/feature_extractor.py` - Feature extraction (Acoustic, Wav2Vec2, Hybrid)
   - `src/uncertainty.py` - 4 uncertainty strategies (Entropy, Least Confidence, Margin, Random)
4. **Documentation:**
   - `IMPLEMENTATION_PLAN.md` - Detailed 8-week roadmap
   - `README.md` - Project overview
   - `GETTING_STARTED.md` - This file

### 📁 Project Structure Created

```
dysarthria_detection/
├── config/
│   ├── __init__.py              ✅ Created
│   ├── config.py                ✅ Created
│   └── experiment_config.yaml   ✅ Created
├── src/
│   ├── __init__.py              ✅ Created
│   ├── utils.py                 ✅ Created
│   ├── data_loader.py           ✅ Created
│   ├── feature_extractor.py     ✅ Created
│   ├── uncertainty.py           ✅ Created
│   ├── models.py                ⏳ TODO (Week 1)
│   ├── active_learning.py       ⏳ TODO (Week 1)
│   └── evaluation.py            ⏳ TODO (Week 1)
├── experiments/                 ⏳ TODO (Week 2-6)
├── tests/                       ⏳ TODO (Week 1-2)
├── scripts/
│   └── setup_project.py         ✅ Created
└── [data, features, models, results, notebooks, docs folders]
```

## 🎯 Next Steps

### Immediate (Today)

1. **Activate virtual environment:**
   ```bash
   cd /Users/vishwasyeleshwaram/Desktop/Projects/hackathon
   source venv/bin/activate
   ```

2. **Install dependencies (if not done):**
   ```bash
   pip install -r requirements.txt
   ```

3. **Test existing modules:**
   ```bash
   # Test configuration
   python config/config.py
   
   # Test utilities
   python src/utils.py
   
   # Test uncertainty strategies
   python src/uncertainty.py
   ```

### Week 1 - Remaining Tasks

#### Task 1: Implement `src/models.py` (2-3 hours)

**What to do:**
- Migrate model training code from notebook Cell 12
- Implement wrapper classes for:
  - RandomForestClassifier
  - XGBoostClassifier
  - ANNClassifier (MLPClassifier)
  - SVMClassifier
  - LogisticRegression
  - KNNClassifier
- Add `train_model()`, `evaluate_model()`, `save_model()`, `load_model()` functions

**Template structure:**
```python
class BaseClassifier:
    def __init__(self, **kwargs):
        self.model = None
    
    def fit(self, X, y):
        pass
    
    def predict(self, X):
        pass
    
    def predict_proba(self, X):
        pass

class RandomForestClassifier(BaseClassifier):
    # Implement...
```

**Verification:**
```bash
python src/models.py  # Should run tests
```

#### Task 2: Implement `src/active_learning.py` (3-4 hours)

**What to do:**
- Migrate active learning loop from notebook Cells 17, 19, 21
- Implement `ActiveLearner` class with:
  - `__init__(model, uncertainty_fn, n_iter, batch_size)`
  - `run(labeled_df, unlabeled_df, test_df, features_dict)`
  - `select_uncertain_samples()`
  - `update_labeled_pool()`

**Template structure:**
```python
class ActiveLearner:
    def __init__(self, model, uncertainty_fn, n_iter=25, batch_size=25):
        self.model = model
        self.uncertainty_fn = uncertainty_fn
        self.n_iter = n_iter
        self.batch_size = batch_size
    
    def run(self, labeled_df, unlabeled_df, test_df, features_dict):
        # Main AL loop
        results = {'accuracies': [], 'f1_scores': [], 'iterations': []}
        
        for iteration in range(self.n_iter):
            # 1. Train model on labeled data
            # 2. Predict on unlabeled data
            # 3. Compute uncertainties
            # 4. Select top-K uncertain samples
            # 5. Add to labeled pool
            # 6. Evaluate on test set
            # 7. Log results
        
        return results
```

**Verification:**
```bash
python src/active_learning.py  # Should run tests
```

#### Task 3: Implement `src/evaluation.py` (2 hours)

**What to do:**
- Implement evaluation metrics:
  - `compute_metrics(y_true, y_pred)` → dict
  - `compute_confusion_matrix(y_true, y_pred)` → np.ndarray
  - `plot_learning_curve(accuracies, strategy_name)` → fig
  - `plot_confusion_matrix(cm, labels)` → fig
  - `generate_classification_report(y_true, y_pred)` → str
  - `save_results_table(results, path)`

**Template structure:**
```python
def compute_metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='macro'),
        'recall': recall_score(y_true, y_pred, average='macro'),
        'f1_score': f1_score(y_true, y_pred, average='macro')
    }
```

**Verification:**
```bash
python src/evaluation.py  # Should run tests
```

#### Task 4: Write Unit Tests (2 hours)

**What to do:**
- Create test files in `tests/`:
  - `test_data_loader.py`
  - `test_feature_extractor.py`
  - `test_models.py`
  - `test_active_learning.py`
  - `test_uncertainty.py`
  - `test_evaluation.py`

**Example test:**
```python
# tests/test_uncertainty.py
import numpy as np
from src.uncertainty import entropy_sampling

def test_entropy_sampling():
    probs = np.array([[0.9, 0.1], [0.5, 0.5], [0.7, 0.3]])
    uncertainties = entropy_sampling(probs)
    
    assert len(uncertainties) == 3
    assert uncertainties[1] > uncertainties[0]  # [0.5, 0.5] more uncertain than [0.9, 0.1]
```

**Run tests:**
```bash
pytest tests/ -v
```

### Week 1 - End Goal

By end of Week 1, you should have:
- ✅ All core modules implemented
- ✅ Unit tests passing
- ✅ Able to run: `python src/data_loader.py` (loads Kaggle data)
- ✅ Able to run: `python src/models.py` (trains baseline models)
- ✅ Able to run: `python src/active_learning.py` (runs AL loop)
- ✅ Results match notebook (±0.01 accuracy)

## 📚 Key Resources

### Documentation
- **Implementation Plan:** `IMPLEMENTATION_PLAN.md` - Full 8-week roadmap
- **Research Report:** `COMPREHENSIVE_RESEARCH_REPORT.md` - Research context
- **README:** `README.md` - Project overview

### Code Reference
- **Original Notebook:** `Dysarthria_Detection_using_Active_Learning_The_Final.ipynb`
- **Existing Features:** `features.pkl` (29 MB), `features_torgo.pkl` (108 MB)
- **Baseline Model:** `best_baseline_model.joblib` (4 MB)

### Configuration
- **Config File:** `config/experiment_config.yaml`
- **Config Module:** `config/config.py`

## 🔍 How to Migrate Code from Notebook

### Step 1: Identify the cell
Find the relevant cell in the notebook (e.g., Cell 12 for models)

### Step 2: Extract core logic
Copy the core functionality (not the test/demo code)

### Step 3: Refactor into functions/classes
Organize code into reusable functions or classes

### Step 4: Add documentation
Add docstrings and type hints

### Step 5: Test
Write unit tests and verify results match notebook

### Example: Migrating Model Training

**Notebook Cell 12:**
```python
from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
```

**Refactored in `src/models.py`:**
```python
class RandomForestClassifier(BaseClassifier):
    def __init__(self, n_estimators=200, random_state=42, **kwargs):
        from sklearn.ensemble import RandomForestClassifier as SKRF
        self.model = SKRF(n_estimators=n_estimators, random_state=random_state, **kwargs)
    
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)
```

## 💡 Tips

1. **Start with models.py** - It's the most straightforward migration
2. **Test incrementally** - Don't write everything at once
3. **Verify against notebook** - Compare results at each step
4. **Use logging** - Add logger.info() statements for debugging
5. **Commit often** - Use git to track progress

## 🐛 Troubleshooting

### Issue: Import errors
**Solution:** Make sure you're in the project root and venv is activated

### Issue: Module not found
**Solution:** Check that `__init__.py` files exist in all package directories

### Issue: Results don't match notebook
**Solution:** 
- Check random seeds are set correctly
- Verify data preprocessing is identical
- Compare intermediate outputs (X_train shape, feature dimensions, etc.)

### Issue: Feature extraction is slow
**Solution:**
- Use GPU for Wav2Vec2 (set `device="cuda"` in config)
- Use cached features (don't recompute)
- Process in batches

## 📞 Questions?

If you get stuck:
1. Check `IMPLEMENTATION_PLAN.md` for detailed guidance
2. Review the original notebook for reference
3. Check existing implemented modules for patterns
4. Review the configuration in `config/experiment_config.yaml`

## 🎯 Success Criteria

You'll know you're on track when:
- ✅ All imports work without errors
- ✅ Tests pass: `pytest tests/ -v`
- ✅ Can load Kaggle data: `python src/data_loader.py`
- ✅ Can extract features: `python src/feature_extractor.py`
- ✅ Can train models: `python src/models.py`
- ✅ Can run AL loop: `python src/active_learning.py`
- ✅ Results match notebook (accuracy ±0.01)

---

**Good luck! 🚀**

Remember: Take it step by step. Week 1 is about getting the infrastructure right. 
The experiments will be much easier once the foundation is solid.
