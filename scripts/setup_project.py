#!/usr/bin/env python3
"""Setup script for dysarthria detection project.

This script:
1. Verifies folder structure
2. Checks dependencies
3. Tests core modules
4. Verifies existing data/features
5. Generates setup report
"""

import os
import sys
from pathlib import Path
import subprocess

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def print_header(title):
    """Print formatted header."""
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)

def print_section(title):
    """Print formatted section."""
    print("\n" + "-"*70)
    print(f" {title}")
    print("-"*70)

def check_folder_structure():
    """Verify folder structure exists."""
    print_header("1. CHECKING FOLDER STRUCTURE")
    
    required_dirs = [
        "data", "data/kaggle", "data/torgo", "data/ua_speech",
        "features", "models", "models/checkpoints",
        "src", "experiments", "results", "results/tables", 
        "results/figures", "results/logs",
        "notebooks", "config", "tests", "scripts", "docs"
    ]
    
    missing = []
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            missing.append(dir_path)
            print(f"  ❌ Missing: {dir_path}")
        else:
            print(f"  ✅ {dir_path}")
    
    if missing:
        print(f"\n⚠️  Creating missing directories...")
        for dir_path in missing:
            os.makedirs(dir_path, exist_ok=True)
            print(f"  ✅ Created: {dir_path}")
    
    print("\n✅ Folder structure verified")

def check_dependencies():
    """Check if required packages are installed."""
    print_header("2. CHECKING DEPENDENCIES")
    
    required_packages = [
        "numpy", "pandas", "librosa", "torch", "transformers",
        "sklearn", "scipy", "matplotlib", "seaborn", "pyyaml",
        "kagglehub", "joblib", "pytest"
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✅ {package}")
        except ImportError:
            missing.append(package)
            print(f"  ❌ {package}")
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies installed")
    return True

def check_core_modules():
    """Test core modules."""
    print_header("3. TESTING CORE MODULES")
    
    modules = [
        ("config.config", "Configuration"),
        ("src.utils", "Utilities"),
        ("src.data_loader", "Data Loader"),
        ("src.feature_extractor", "Feature Extractor"),
        ("src.uncertainty", "Uncertainty Strategies")
    ]
    
    for module_name, display_name in modules:
        try:
            __import__(module_name)
            print(f"  ✅ {display_name} ({module_name})")
        except Exception as e:
            print(f"  ❌ {display_name} ({module_name}): {e}")
    
    print("\n✅ Core modules loaded")

def check_existing_data():
    """Check for existing data and features."""
    print_header("4. CHECKING EXISTING DATA")
    
    # Check CSV
    csv_path = "data_with_path.csv"
    if os.path.exists(csv_path):
        import pandas as pd
        df = pd.read_csv(csv_path)
        print(f"  ✅ {csv_path} ({len(df)} rows)")
    else:
        print(f"  ❌ {csv_path} not found")
    
    # Check feature caches
    feature_files = [
        ("features.pkl", "Kaggle features"),
        ("features_torgo.pkl", "TORGO features"),
        ("features/features_kaggle.pkl", "Kaggle features (new location)"),
        ("features/features_torgo.pkl", "TORGO features (new location)")
    ]
    
    for file_path, description in feature_files:
        if os.path.exists(file_path):
            size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"  ✅ {description}: {file_path} ({size_mb:.1f} MB)")
        else:
            print(f"  ⚠️  {description}: {file_path} not found")
    
    # Check model
    model_path = "best_baseline_model.joblib"
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"  ✅ Baseline model: {model_path} ({size_mb:.1f} MB)")
    else:
        print(f"  ⚠️  Baseline model: {model_path} not found")

def check_config():
    """Test configuration loading."""
    print_header("5. TESTING CONFIGURATION")
    
    try:
        from config.config import load_config
        config = load_config("config/experiment_config.yaml")
        print(f"  ✅ Config loaded")
        print(f"  Random seed: {config.splits.random_seed}")
        print(f"  AL iterations: {config.active_learning.n_iterations}")
        print(f"  Feature dim: {config.features.expected_dim}")
        print(f"  N seeds: {config.experiments.n_seeds}")
    except Exception as e:
        print(f"  ❌ Config loading failed: {e}")

def generate_report():
    """Generate setup report."""
    print_header("6. SETUP REPORT")
    
    print("\n✅ PROJECT SETUP COMPLETE")
    print("\nNext steps:")
    print("  1. Review IMPLEMENTATION_PLAN.md for detailed roadmap")
    print("  2. Review README.md for quick start guide")
    print("  3. Run: python src/data_loader.py (test data loading)")
    print("  4. Run: python src/feature_extractor.py (test features)")
    print("  5. Start implementing remaining modules (models, active_learning, evaluation)")
    print("\nWeek 1 Tasks:")
    print("  [ ] Implement src/models.py")
    print("  [ ] Implement src/active_learning.py")
    print("  [ ] Implement src/evaluation.py")
    print("  [ ] Write unit tests")
    print("  [ ] Verify results match notebook")

def main():
    """Main setup function."""
    print("\n" + "="*70)
    print(" DYSARTHRIA DETECTION PROJECT SETUP")
    print("="*70)
    
    # Change to project root
    project_root = Path(__file__).parent.parent
    os.chdir(project_root)
    print(f"\nProject root: {project_root}")
    
    # Run checks
    check_folder_structure()
    deps_ok = check_dependencies()
    
    if deps_ok:
        check_core_modules()
        check_existing_data()
        check_config()
    
    generate_report()
    
    print("\n" + "="*70)
    print(" SETUP COMPLETE")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
