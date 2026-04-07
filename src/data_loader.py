"""Data loading and preprocessing for dysarthria detection.

This module handles:
- Loading Kaggle, TORGO, and UA-Speech datasets
- Speaker-wise train/test splits
- Labeled/unlabeled splits for active learning
- Data validation and cleaning
"""

import os
import re
import pandas as pd
import librosa
import kagglehub
from pathlib import Path
from typing import Tuple, Optional, List
from sklearn.model_selection import GroupShuffleSplit, train_test_split
import logging

logger = logging.getLogger(__name__)


class DysarthriaDataset:
    """Base class for dysarthria datasets."""
    
    def __init__(self, name: str, data_path: Optional[str] = None):
        """Initialize dataset.
        
        Args:
            name: Dataset name
            data_path: Path to dataset (optional)
        """
        self.name = name
        self.data_path = data_path
        self.df = None
    
    def load(self) -> pd.DataFrame:
        """Load dataset. To be implemented by subclasses."""
        raise NotImplementedError
    
    def validate(self) -> bool:
        """Validate dataset integrity."""
        if self.df is None:
            return False
        
        required_cols = ['wav_path', 'is_dysarthria', 'speaker_id']
        return all(col in self.df.columns for col in required_cols)


class KaggleDataset(DysarthriaDataset):
    """Kaggle dysarthria dataset loader.
    
    Handles loading from kagglehub and preprocessing.
    """
    
    def __init__(self, csv_path: str = "data_with_path.csv"):
        """Initialize Kaggle dataset.
        
        Args:
            csv_path: Path to reference CSV with labels
        """
        super().__init__("Kaggle")
        self.csv_path = csv_path
    
    def load(self) -> pd.DataFrame:
        """Load Kaggle dataset.
        
        Returns:
            DataFrame with columns: wav_path, txt_path, prompt, gender, 
                                   is_dysarthria, speaker_id
        """
        logger.info("Loading Kaggle dataset...")
        
        # Download dataset
        dataset_path = kagglehub.dataset_download(
            "poojag718/dysarthria-and-nondysarthria-speech-dataset"
        )
        logger.info(f"Dataset downloaded at: {dataset_path}")
        
        # Load reference CSV
        csv_candidates = [
            os.path.join(dataset_path, self.csv_path),
            self.csv_path
        ]
        csv_path = next((p for p in csv_candidates if os.path.isfile(p)), None)
        
        if csv_path is None:
            raise FileNotFoundError(
                f"{self.csv_path} not found. Place it in project root or dataset folder."
            )
        
        df_ref = pd.read_csv(csv_path)
        logger.info(f"Loaded reference CSV with {len(df_ref)} rows")
        
        # Normalize paths in reference CSV
        df_ref["Wav_path"] = df_ref["Wav_path"].apply(
            lambda x: self._normalize_path(x, dataset_path)
        )
        
        # Build manifest from audio files
        manifest = self._build_manifest(dataset_path)
        df_manifest = pd.DataFrame(manifest)
        logger.info(f"Built manifest with {len(df_manifest)} audio files")
        
        # Merge with reference CSV
        df_merged = pd.merge(
            df_manifest,
            df_ref[['Wav_path', 'Is_dysarthria', 'Gender', 'Prompts']],
            left_on='wav_path',
            right_on='Wav_path',
            how='left'
        )
        
        # Clean and normalize labels
        df_merged['is_dysarthria'] = df_merged['Is_dysarthria'].apply(self._map_to_int_label)
        df_merged['gender'] = df_merged['Gender'].fillna(df_merged['gender'])
        df_merged['prompt'] = df_merged['Prompts'].fillna(df_merged['prompt'])
        df_merged = df_merged.drop(columns=['Wav_path', 'Gender', 'Prompts'])
        
        # Extract speaker ID
        df_merged["speaker_id"] = df_merged["wav_path"].apply(self._extract_speaker_id)
        
        self.df = df_merged
        logger.info(f"✅ Loaded {len(self.df)} samples from {self.df['speaker_id'].nunique()} speakers")
        
        return self.df
    
    @staticmethod
    def _normalize_path(wav_cell: str, root: str) -> str:
        """Normalize CSV paths to absolute paths.
        
        Handles Kaggle paths like /kaggle/input/... and relative paths.
        
        Args:
            wav_cell: Path from CSV
            root: Dataset root directory
            
        Returns:
            Normalized absolute path
        """
        s = str(wav_cell).replace("\\", "/").strip()
        
        if os.path.isfile(s):
            return os.path.normpath(s)
        
        # Handle Kaggle marker
        marker = "Dysarthria and Non Dysarthria"
        i = s.find(marker)
        if i >= 0:
            rel = s[i:]
            return os.path.normpath(os.path.join(root, rel))
        
        # Handle dataset token
        low = s.lower()
        token = "dysarthria-and-nondysarthria-speech-dataset/"
        if token in low:
            rest = s[low.index(token) + len(token):].lstrip("/")
            return os.path.normpath(os.path.join(root, rest))
        
        # Handle relative paths
        if not os.path.isabs(s):
            return os.path.normpath(os.path.join(root, s))
        
        return os.path.normpath(s)
    
    @staticmethod
    def _map_to_int_label(x) -> int:
        """Map string labels to integers.
        
        Args:
            x: Label (string or int)
            
        Returns:
            0 (non-dysarthric), 1 (dysarthric), or -1 (invalid)
        """
        if isinstance(x, str):
            x = x.lower()
            if x in ['yes', 'true', '1', 'dysarthria']:
                return 1
            elif x in ['no', 'false', '0', 'nondysarthria']:
                return 0
        return -1
    
    @staticmethod
    def _extract_speaker_id(wav_path: str) -> str:
        """Extract speaker ID from file path.
        
        Pattern: /(F|M)C?\\d{2}/
        Examples: F01, MC04, F03
        
        Args:
            wav_path: Path to audio file
            
        Returns:
            Speaker ID string
        """
        match = re.search(r'/(F|M)C?\d{2}/', wav_path)
        if match:
            return match.group(0).strip("/")
        return "UNKNOWN"
    
    def _build_manifest(self, dataset_path: str) -> List[dict]:
        """Walk dataset and build manifest of audio files.
        
        Args:
            dataset_path: Root path of dataset
            
        Returns:
            List of dictionaries with file info
        """
        manifest = []
        
        for root, _, files in os.walk(dataset_path):
            for f in files:
                if f.lower().endswith(".wav"):
                    wav_path = os.path.join(root, f)
                    base = os.path.splitext(f)[0]
                    
                    # Find transcript
                    session_dir = os.path.dirname(root)
                    txt_folder = os.path.join(session_dir, "Txt")
                    txt_path = os.path.join(txt_folder, base + ".txt")
                    
                    if os.path.exists(txt_path):
                        with open(txt_path, "r", encoding="utf-8", errors="ignore") as fp:
                            transcript = fp.read().strip()
                    else:
                        txt_path = "N/A"
                        transcript = "MASKED"
                    
                    # Validate audio
                    try:
                        _y, _sr = librosa.load(wav_path, sr=None)
                        valid = True
                    except Exception as e:
                        logger.warning(f"Failed to load {wav_path}: {e}")
                        valid = False
                    
                    if valid:
                        manifest.append({
                            "wav_path": wav_path,
                            "txt_path": txt_path,
                            "prompt": transcript,
                            "gender": "Unknown",
                            "is_dysarthria": -1
                        })
        
        return manifest


class TORGODataset(DysarthriaDataset):
    """TORGO dataset loader."""
    
    def __init__(self, data_path: str = "data/torgo/raw"):
        """Initialize TORGO dataset.
        
        Args:
            data_path: Path to TORGO dataset
        """
        super().__init__("TORGO", data_path)
    
    def load(self) -> pd.DataFrame:
        """Load TORGO dataset.
        
        Returns:
            DataFrame with TORGO samples
        """
        logger.info("Loading TORGO dataset...")
        
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"TORGO dataset not found at {self.data_path}")
        
        # TODO: Implement TORGO-specific loading logic
        # TORGO has different structure than Kaggle
        
        manifest = []
        # Implement TORGO file walking and parsing
        
        self.df = pd.DataFrame(manifest)
        logger.info(f"✅ Loaded {len(self.df)} TORGO samples")
        
        return self.df


class UASpeechDataset(DysarthriaDataset):
    """UA-Speech dataset loader."""
    
    def __init__(self, data_path: str = "data/ua_speech/raw"):
        """Initialize UA-Speech dataset.
        
        Args:
            data_path: Path to UA-Speech dataset
        """
        super().__init__("UA-Speech", data_path)
    
    def load(self) -> pd.DataFrame:
        """Load UA-Speech dataset.
        
        Returns:
            DataFrame with UA-Speech samples
        """
        logger.info("Loading UA-Speech dataset...")
        
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"UA-Speech dataset not found at {self.data_path}")
        
        # TODO: Implement UA-Speech-specific loading logic
        
        manifest = []
        # Implement UA-Speech file walking and parsing
        
        self.df = pd.DataFrame(manifest)
        logger.info(f"✅ Loaded {len(self.df)} UA-Speech samples")
        
        return self.df


# ============================================================
# HIGH-LEVEL FUNCTIONS
# ============================================================

def load_kaggle_data(csv_path: str = "data_with_path.csv") -> pd.DataFrame:
    """Load Kaggle dataset.
    
    Args:
        csv_path: Path to reference CSV
        
    Returns:
        DataFrame with Kaggle samples
    """
    dataset = KaggleDataset(csv_path)
    return dataset.load()


def load_torgo_data(data_path: str = "data/torgo/raw") -> pd.DataFrame:
    """Load TORGO dataset.
    
    Args:
        data_path: Path to TORGO dataset
        
    Returns:
        DataFrame with TORGO samples
    """
    dataset = TORGODataset(data_path)
    return dataset.load()


def load_ua_speech_data(data_path: str = "data/ua_speech/raw") -> pd.DataFrame:
    """Load UA-Speech dataset.
    
    Args:
        data_path: Path to UA-Speech dataset
        
    Returns:
        DataFrame with UA-Speech samples
    """
    dataset = UASpeechDataset(data_path)
    return dataset.load()


def create_speaker_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create speaker-wise train/test split.
    
    Ensures no speaker appears in both train and test sets.
    
    Args:
        df: Input DataFrame with 'speaker_id' column
        test_size: Fraction of speakers for test set
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, test_df)
    """
    logger.info(f"Creating speaker-wise split (test_size={test_size})...")
    
    gss = GroupShuffleSplit(test_size=test_size, random_state=random_state, n_splits=1)
    train_idx, test_idx = next(gss.split(df, groups=df["speaker_id"]))
    
    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)
    
    # Verify no leakage
    train_speakers = set(df_train["speaker_id"])
    test_speakers = set(df_test["speaker_id"])
    overlap = train_speakers & test_speakers
    
    if overlap:
        raise ValueError(f"Speaker leakage detected: {overlap}")
    
    logger.info(f"✅ Train: {len(df_train)} samples ({len(train_speakers)} speakers)")
    logger.info(f"✅ Test: {len(df_test)} samples ({len(test_speakers)} speakers)")
    logger.info(f"✅ No speaker overlap verified")
    
    return df_train, df_test


def create_labeled_unlabeled_split(
    df_train: pd.DataFrame,
    labeled_ratio: float = 0.3,
    random_state: int = 42,
    mask_unlabeled: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split training data into labeled and unlabeled sets.
    
    For active learning simulation.
    
    Args:
        df_train: Training DataFrame
        labeled_ratio: Fraction of training data to keep labeled
        random_state: Random seed
        mask_unlabeled: If True, mask labels in unlabeled set
        
    Returns:
        Tuple of (labeled_df, unlabeled_df)
    """
    logger.info(f"Creating labeled/unlabeled split (labeled_ratio={labeled_ratio})...")
    
    # Stratified split
    df_labeled, df_unlabeled = train_test_split(
        df_train,
        test_size=(1 - labeled_ratio),
        stratify=df_train["is_dysarthria"],
        random_state=random_state
    )
    
    # Mask unlabeled data
    if mask_unlabeled:
        df_unlabeled = df_unlabeled.copy()
        df_unlabeled["prompt"] = "MASKED"
        df_unlabeled["is_dysarthria"] = "MASKED"
    
    logger.info(f"✅ Labeled: {len(df_labeled)} samples")
    logger.info(f"✅ Unlabeled: {len(df_unlabeled)} samples")
    
    # Print label distribution
    label_dist = df_labeled["is_dysarthria"].value_counts(normalize=True)
    logger.info(f"Label distribution (labeled): {label_dist.to_dict()}")
    
    return df_labeled, df_unlabeled


def build_feature_matrix(
    df: pd.DataFrame,
    features_dict: dict,
    require_labels: bool = True
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    """Build feature matrix X and label vector y from DataFrame.
    
    Args:
        df: DataFrame with wav_path and is_dysarthria columns
        features_dict: Dictionary mapping wav_path to feature vectors
        require_labels: If True, skip samples without valid labels
        
    Returns:
        Tuple of (X, y, paths)
        - X: Feature matrix (n_samples, n_features)
        - y: Label vector (n_samples,) or None if require_labels=False
        - paths: List of wav_path strings
    """
    import numpy as np
    
    X, y, paths = [], [], []
    
    for _, row in df.iterrows():
        path = row["wav_path"]
        label = row["is_dysarthria"]
        
        # Skip if features not available
        if path not in features_dict:
            continue
        
        # Handle labels
        if require_labels:
            # Skip masked or invalid labels
            if pd.isna(label) or label == "MASKED" or label not in [0, 1]:
                continue
            y.append(int(label))
        else:
            y.append(None)
        
        X.append(features_dict[path])
        paths.append(path)
    
    X = np.array(X)
    y = np.array(y) if require_labels else None
    
    return X, y, paths


def print_dataset_statistics(df: pd.DataFrame, name: str = "Dataset"):
    """Print dataset statistics.
    
    Args:
        df: DataFrame
        name: Dataset name
    """
    print(f"\n{'='*60}")
    print(f" {name} Statistics")
    print(f"{'='*60}")
    print(f"Total samples: {len(df)}")
    print(f"Speakers: {df['speaker_id'].nunique()}")
    
    if 'is_dysarthria' in df.columns:
        label_counts = df['is_dysarthria'].value_counts()
        print(f"\nLabel distribution:")
        for label, count in label_counts.items():
            pct = count / len(df) * 100
            print(f"  {label}: {count} ({pct:.1f}%)")
    
    if 'gender' in df.columns:
        gender_counts = df['gender'].value_counts()
        print(f"\nGender distribution:")
        for gender, count in gender_counts.items():
            pct = count / len(df) * 100
            print(f"  {gender}: {count} ({pct:.1f}%)")
    
    print(f"{'='*60}\n")


# ============================================================
# MAIN FUNCTION FOR TESTING
# ============================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Test Kaggle data loading
    print("Testing Kaggle data loading...")
    df = load_kaggle_data()
    print_dataset_statistics(df, "Kaggle")
    
    # Test speaker split
    print("\nTesting speaker-wise split...")
    df_train, df_test = create_speaker_split(df, test_size=0.2, random_state=42)
    print_dataset_statistics(df_train, "Train")
    print_dataset_statistics(df_test, "Test")
    
    # Test labeled/unlabeled split
    print("\nTesting labeled/unlabeled split...")
    df_labeled, df_unlabeled = create_labeled_unlabeled_split(
        df_train, labeled_ratio=0.3, random_state=42
    )
    print_dataset_statistics(df_labeled, "Labeled")
    print(f"Unlabeled samples: {len(df_unlabeled)}")
    
    print("\n✅ All data loading tests passed!")
