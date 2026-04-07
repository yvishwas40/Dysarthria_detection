"""Configuration management for experiments."""

import os
import yaml
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path


@dataclass
class DataConfig:
    """Data configuration."""
    kaggle_csv_path: str = "data_with_path.csv"
    kaggle_cache: str = "features/features_kaggle.pkl"
    torgo_path: str = "data/torgo/raw"
    torgo_cache: str = "features/features_torgo.pkl"
    ua_speech_path: str = "data/ua_speech/raw"
    ua_speech_cache: str = "features/features_ua.pkl"


@dataclass
class SplitConfig:
    """Data split configuration."""
    train_test_ratio: float = 0.8
    test_size: float = 0.2
    labeled_ratio: float = 0.3
    unlabeled_ratio: float = 0.7
    random_seed: int = 42
    stratify: bool = True
    group_by_speaker: bool = True


@dataclass
class PreprocessingConfig:
    """Audio preprocessing configuration."""
    sample_rate: int = 16000
    mono: bool = True
    normalize: bool = True
    trim_silence: bool = True
    top_db: int = 20
    max_duration: float = 20.0
    min_duration: float = 0.1


@dataclass
class FeatureConfig:
    """Feature extraction configuration."""
    # Acoustic features
    n_mfcc: int = 13
    n_chroma: int = 12
    n_spectral_contrast: int = 7
    n_fft: int = 2048
    hop_length: int = 512
    
    # Wav2Vec features
    wav2vec_model: str = "facebook/wav2vec2-base"
    wav2vec_pooling: str = "mean"
    wav2vec_hidden_size: int = 768
    device: str = "cuda"
    
    # Hybrid
    use_acoustic: bool = True
    use_wav2vec: bool = True
    expected_dim: int = 801


@dataclass
class ModelConfig:
    """Model hyperparameters."""
    name: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActiveLearningConfig:
    """Active learning configuration."""
    n_iterations: int = 25
    batch_size: int = 25
    batch_percentage: float = 0.02
    strategies: List[str] = field(default_factory=lambda: ["entropy", "least_confidence", "margin", "random"])
    max_iterations: int = 25
    convergence_threshold: float = 0.001
    min_unlabeled: int = 10


@dataclass
class ExperimentConfig:
    """Experiment configuration."""
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1011])
    n_seeds: int = 5
    significance_level: float = 0.05


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig
    splits: SplitConfig
    preprocessing: PreprocessingConfig
    features: FeatureConfig
    active_learning: ActiveLearningConfig
    experiments: ExperimentConfig
    
    # Paths
    project_root: Path = field(default_factory=Path.cwd)
    results_dir: Path = field(default_factory=lambda: Path("results"))
    
    def __post_init__(self):
        """Convert paths to absolute."""
        self.project_root = Path(self.project_root).resolve()
        self.results_dir = self.project_root / self.results_dir


def load_config(config_path: str = "config/experiment_config.yaml") -> Config:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Config object
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Parse nested configs
    data_config = DataConfig(**config_dict.get('data', {}).get('kaggle', {}))
    split_config = SplitConfig(**config_dict.get('splits', {}))
    preprocessing_config = PreprocessingConfig(**config_dict.get('preprocessing', {}))
    
    # Feature config
    feature_dict = config_dict.get('features', {})
    feature_config = FeatureConfig(
        n_mfcc=feature_dict.get('acoustic', {}).get('n_mfcc', 13),
        n_chroma=feature_dict.get('acoustic', {}).get('n_chroma', 12),
        n_spectral_contrast=feature_dict.get('acoustic', {}).get('n_spectral_contrast', 7),
        wav2vec_model=feature_dict.get('wav2vec', {}).get('model_name', 'facebook/wav2vec2-base'),
        device=feature_dict.get('wav2vec', {}).get('device', 'cuda')
    )
    
    al_config = ActiveLearningConfig(**config_dict.get('active_learning', {}))
    exp_config = ExperimentConfig(**config_dict.get('experiments', {}))
    
    return Config(
        data=data_config,
        splits=split_config,
        preprocessing=preprocessing_config,
        features=feature_config,
        active_learning=al_config,
        experiments=exp_config
    )


def save_config(config: Config, output_path: str):
    """Save configuration to YAML file.
    
    Args:
        config: Config object
        output_path: Path to save YAML file
    """
    # Convert to dict (simplified)
    config_dict = {
        'data': {
            'kaggle_csv_path': config.data.kaggle_csv_path,
            'kaggle_cache': config.data.kaggle_cache
        },
        'splits': {
            'train_test_ratio': config.splits.train_test_ratio,
            'labeled_ratio': config.splits.labeled_ratio,
            'random_seed': config.splits.random_seed
        },
        # Add more as needed
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False)


if __name__ == "__main__":
    # Test config loading
    config = load_config()
    print("✅ Config loaded successfully")
    print(f"Random seed: {config.splits.random_seed}")
    print(f"AL iterations: {config.active_learning.n_iterations}")
    print(f"Feature dim: {config.features.expected_dim}")
