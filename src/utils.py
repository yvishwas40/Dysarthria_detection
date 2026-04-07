"""Utility functions for dysarthria detection experiments.

This module provides helper functions for:
- Random seed setting
- Directory management
- Logging setup
- Configuration loading
"""

import os
import random
import logging
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional


def set_all_seeds(seed: int = 42):
    """Set random seeds for reproducibility.
    
    Sets seeds for:
    - Python random
    - NumPy
    - PyTorch (CPU and CUDA)
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For deterministic behavior (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_directories(paths: List[str], exist_ok: bool = True):
    """Create directories if they don't exist.
    
    Args:
        paths: List of directory paths to create
        exist_ok: If True, don't raise error if directory exists
    """
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=exist_ok)


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True
) -> logging.Logger:
    """Setup logger with file and console handlers.
    
    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level
        console: If True, also log to console
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    
    # Console handler
    if console:
        ch = logging.StreamHandler()
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    
    return logger


def get_project_root() -> Path:
    """Get project root directory.
    
    Returns:
        Path to project root
    """
    current = Path(__file__).resolve()
    # Go up from src/utils.py to project root
    return current.parent.parent


def ensure_directory(path: str) -> str:
    """Ensure directory exists, create if not.
    
    Args:
        path: Directory path
        
    Returns:
        Absolute path to directory
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    return str(Path(path).resolve())


def count_parameters(model) -> int:
    """Count trainable parameters in a model.
    
    Args:
        model: PyTorch model or sklearn model
        
    Returns:
        Number of trainable parameters
    """
    if hasattr(model, 'parameters'):
        # PyTorch model
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        # sklearn model - approximate
        return 0


def format_time(seconds: float) -> str:
    """Format seconds into human-readable time.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string (e.g., "2h 30m 15s")
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def print_section(title: str, width: int = 60):
    """Print formatted section header.
    
    Args:
        title: Section title
        width: Total width of header
    """
    print("\n" + "=" * width)
    print(f" {title}")
    print("=" * width)


def print_subsection(title: str, width: int = 60):
    """Print formatted subsection header.
    
    Args:
        title: Subsection title
        width: Total width of header
    """
    print("\n" + "-" * width)
    print(f" {title}")
    print("-" * width)


if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test seed setting
    set_all_seeds(42)
    print("✅ Seeds set")
    
    # Test logger
    logger = setup_logger("test", log_file="test.log")
    logger.info("Test log message")
    print("✅ Logger setup")
    
    # Test directory creation
    create_directories(["test_dir/subdir"])
    print("✅ Directory created")
    
    # Cleanup
    import shutil
    shutil.rmtree("test_dir")
    os.remove("test.log")
    
    print("\n✅ All utility tests passed")
