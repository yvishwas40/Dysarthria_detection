"""Feature extraction for dysarthria detection.

This module implements:
- Acoustic feature extraction (MFCCs, Chroma, Spectral Contrast, ZCR)
- Deep feature extraction (Wav2Vec2 embeddings)
- Hybrid feature combination
- Feature caching for efficiency
"""

import numpy as np
import librosa
import torch
import pickle
import os
from pathlib import Path
from typing import Optional, Dict
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import logging

logger = logging.getLogger(__name__)


class FeatureExtractor:
    """Base class for feature extractors."""
    
    def __init__(self, name: str):
        """Initialize feature extractor.
        
        Args:
            name: Extractor name
        """
        self.name = name
    
    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Extract features from audio. To be implemented by subclasses.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Feature vector
        """
        raise NotImplementedError
    
    def get_feature_dim(self) -> int:
        """Get feature dimensionality."""
        raise NotImplementedError


class AcousticFeatureExtractor(FeatureExtractor):
    """Extract traditional acoustic features.
    
    Features:
    - MFCCs (mean + std): 26-dim
    - Chroma (mean): 12-dim
    - Spectral Contrast (mean): 7-dim
    - Zero-Crossing Rate (mean): 1-dim
    Total: 46-dim (or 33-dim if only means)
    """
    
    def __init__(self, n_mfcc: int = 13, include_std: bool = True):
        """Initialize acoustic feature extractor.
        
        Args:
            n_mfcc: Number of MFCC coefficients
            include_std: If True, include MFCC std (doubles MFCC dim)
        """
        super().__init__("Acoustic")
        self.n_mfcc = n_mfcc
        self.include_std = include_std
        self._dim = (n_mfcc * 2 if include_std else n_mfcc) + 12 + 7 + 1
    
    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Extract acoustic features.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Acoustic feature vector
        """
        try:
            # Adaptive n_fft for short audio
            n_fft = min(2048, max(len(audio), 256))
            
            # 1. MFCCs
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc, n_fft=n_fft)
            mfcc_mean = np.mean(mfcc, axis=1)
            
            if self.include_std:
                mfcc_std = np.std(mfcc, axis=1)
                mfcc_feat = np.concatenate([mfcc_mean, mfcc_std])
            else:
                mfcc_feat = mfcc_mean
            
            # 2. Chroma
            stft = np.abs(librosa.stft(audio, n_fft=n_fft))
            chroma = librosa.feature.chroma_stft(S=stft, sr=sr)
            chroma_mean = np.mean(chroma, axis=1)
            
            # 3. Spectral Contrast
            spec_contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
            spec_contrast_mean = np.mean(spec_contrast, axis=1)
            
            # 4. Zero-Crossing Rate
            zcr = np.mean(librosa.feature.zero_crossing_rate(audio))
            
            # Concatenate all features
            features = np.concatenate([mfcc_feat, chroma_mean, spec_contrast_mean, [zcr]])
            
            return features
        
        except Exception as e:
            logger.warning(f"Acoustic feature extraction failed: {e}")
            # Return zero vector
            return np.zeros(self._dim)
    
    def get_feature_dim(self) -> int:
        """Get feature dimensionality."""
        return self._dim


class Wav2VecFeatureExtractor(FeatureExtractor):
    """Extract Wav2Vec2 embeddings.
    
    Uses facebook/wav2vec2-base pretrained model.
    Mean-pools hidden states across time.
    Output: 768-dim vector
    """
    
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        pooling: str = "mean",
        device: str = "cuda"
    ):
        """Initialize Wav2Vec2 feature extractor.
        
        Args:
            model_name: Pretrained model name
            pooling: Pooling strategy ("mean", "max", "last")
            device: Device to run model on
        """
        super().__init__("Wav2Vec")
        self.model_name = model_name
        self.pooling = pooling
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # Load model
        logger.info(f"Loading {model_name}...")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2Model.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        self._dim = self.model.config.hidden_size  # 768 for base
        logger.info(f"✅ Wav2Vec2 loaded (hidden_size={self._dim})")
    
    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Extract Wav2Vec2 embeddings.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Wav2Vec2 embedding vector
        """
        try:
            # Pad short audio
            min_len = int(0.1 * sr)  # 0.1 second minimum
            if len(audio) < min_len:
                audio = np.pad(audio, (0, min_len - len(audio)))
            
            # Process audio
            inputs = self.processor(
                audio,
                sampling_rate=sr,
                return_tensors="pt",
                padding=True
            )
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model(inputs.input_values.to(self.device))
            
            # Pool hidden states
            hidden_states = outputs.last_hidden_state.squeeze(0).cpu().numpy()
            
            if self.pooling == "mean":
                embedding = np.mean(hidden_states, axis=0)
            elif self.pooling == "max":
                embedding = np.max(hidden_states, axis=0)
            elif self.pooling == "last":
                embedding = hidden_states[-1]
            else:
                raise ValueError(f"Unknown pooling: {self.pooling}")
            
            return embedding
        
        except Exception as e:
            logger.warning(f"Wav2Vec2 feature extraction failed: {e}")
            return np.zeros(self._dim)
    
    def get_feature_dim(self) -> int:
        """Get feature dimensionality."""
        return self._dim


class HybridFeatureExtractor(FeatureExtractor):
    """Extract hybrid acoustic + Wav2Vec2 features.
    
    Combines:
    - Acoustic features: 33-dim or 46-dim
    - Wav2Vec2 embeddings: 768-dim
    Total: 801-dim (33+768) or 814-dim (46+768)
    """
    
    def __init__(
        self,
        n_mfcc: int = 13,
        include_mfcc_std: bool = True,
        wav2vec_model: str = "facebook/wav2vec2-base",
        device: str = "cuda"
    ):
        """Initialize hybrid feature extractor.
        
        Args:
            n_mfcc: Number of MFCC coefficients
            include_mfcc_std: Include MFCC std deviation
            wav2vec_model: Wav2Vec2 model name
            device: Device for Wav2Vec2
        """
        super().__init__("Hybrid")
        
        self.acoustic_extractor = AcousticFeatureExtractor(
            n_mfcc=n_mfcc,
            include_std=include_mfcc_std
        )
        self.wav2vec_extractor = Wav2VecFeatureExtractor(
            model_name=wav2vec_model,
            device=device
        )
        
        self._dim = (
            self.acoustic_extractor.get_feature_dim() +
            self.wav2vec_extractor.get_feature_dim()
        )
        
        logger.info(f"✅ Hybrid extractor initialized (dim={self._dim})")
    
    def extract(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Extract hybrid features.
        
        Args:
            audio: Audio signal
            sr: Sample rate
            
        Returns:
            Hybrid feature vector
        """
        acoustic = self.acoustic_extractor.extract(audio, sr)
        wav2vec = self.wav2vec_extractor.extract(audio, sr)
        
        hybrid = np.concatenate([acoustic, wav2vec])
        return hybrid
    
    def get_feature_dim(self) -> int:
        """Get feature dimensionality."""
        return self._dim


# ============================================================
# FEATURE CACHING
# ============================================================

def build_feature_cache(
    df: pd.DataFrame,
    extractor: FeatureExtractor,
    cache_path: str,
    force_recompute: bool = False
) -> Dict[str, np.ndarray]:
    """Build and cache features for all samples in DataFrame.
    
    Args:
        df: DataFrame with wav_path column
        extractor: Feature extractor instance
        cache_path: Path to save cache
        force_recompute: If True, recompute all features
        
    Returns:
        Dictionary mapping wav_path to feature vectors
    """
    logger.info(f"Building feature cache: {cache_path}")
    
    # Load existing cache
    if os.path.exists(cache_path) and not force_recompute:
        logger.info(f"Loading existing cache...")
        with open(cache_path, "rb") as f:
            features_dict = pickle.load(f)
        logger.info(f"Loaded {len(features_dict)} cached features")
    else:
        features_dict = {}
    
    # Extract features for missing samples
    n_extracted = 0
    for idx, row in df.iterrows():
        path = row["wav_path"]
        
        if path in features_dict and not force_recompute:
            continue
        
        try:
            # Load audio
            audio, sr = librosa.load(path, sr=16000)
            
            # Extract features
            features = extractor.extract(audio, sr)
            features_dict[path] = features
            n_extracted += 1
            
            if n_extracted % 100 == 0:
                logger.info(f"Extracted {n_extracted}/{len(df)} features...")
        
        except Exception as e:
            logger.error(f"Failed to extract features for {path}: {e}")
    
    # Save cache
    logger.info(f"Saving cache to {cache_path}...")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(features_dict, f)
    
    logger.info(f"✅ Feature cache built: {len(features_dict)} samples")
    return features_dict


def load_feature_cache(cache_path: str) -> Dict[str, np.ndarray]:
    """Load feature cache from disk.
    
    Args:
        cache_path: Path to cache file
        
    Returns:
        Dictionary mapping wav_path to feature vectors
    """
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Feature cache not found: {cache_path}")
    
    logger.info(f"Loading feature cache: {cache_path}")
    with open(cache_path, "rb") as f:
        features_dict = pickle.load(f)
    
    logger.info(f"✅ Loaded {len(features_dict)} features")
    
    # Check feature dimensionality
    if features_dict:
        sample_path = next(iter(features_dict))
        sample_features = features_dict[sample_path]
        logger.info(f"Feature dimension: {sample_features.shape}")
    
    return features_dict


# ============================================================
# MAIN FUNCTION FOR TESTING
# ============================================================

if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Test acoustic features
    print("\n" + "="*60)
    print(" Testing Acoustic Feature Extraction")
    print("="*60)
    
    # Load sample audio
    audio, sr = librosa.load(librosa.example('trumpet'), sr=16000)
    
    acoustic_extractor = AcousticFeatureExtractor(n_mfcc=13, include_std=True)
    acoustic_features = acoustic_extractor.extract(audio, sr)
    
    print(f"Audio length: {len(audio)/sr:.2f}s")
    print(f"Acoustic features shape: {acoustic_features.shape}")
    print(f"Expected dim: {acoustic_extractor.get_feature_dim()}")
    assert acoustic_features.shape[0] == acoustic_extractor.get_feature_dim()
    print("✅ Acoustic extraction passed")
    
    # Test Wav2Vec2 features
    print("\n" + "="*60)
    print(" Testing Wav2Vec2 Feature Extraction")
    print("="*60)
    
    wav2vec_extractor = Wav2VecFeatureExtractor(device="cpu")
    wav2vec_features = wav2vec_extractor.extract(audio, sr)
    
    print(f"Wav2Vec2 features shape: {wav2vec_features.shape}")
    print(f"Expected dim: {wav2vec_extractor.get_feature_dim()}")
    assert wav2vec_features.shape[0] == wav2vec_extractor.get_feature_dim()
    print("✅ Wav2Vec2 extraction passed")
    
    # Test hybrid features
    print("\n" + "="*60)
    print(" Testing Hybrid Feature Extraction")
    print("="*60)
    
    hybrid_extractor = HybridFeatureExtractor(n_mfcc=13, device="cpu")
    hybrid_features = hybrid_extractor.extract(audio, sr)
    
    print(f"Hybrid features shape: {hybrid_features.shape}")
    print(f"Expected dim: {hybrid_extractor.get_feature_dim()}")
    assert hybrid_features.shape[0] == hybrid_extractor.get_feature_dim()
    print("✅ Hybrid extraction passed")
    
    print("\n✅ All feature extraction tests passed!")
