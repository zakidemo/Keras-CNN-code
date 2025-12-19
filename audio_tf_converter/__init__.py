"""
Audio Time-Frequency Converter
==============================

A comprehensive desktop application for converting audio signals to
time-frequency domain representations and saving them as images.

Supports multiple transforms:
- STFT (Short-Time Fourier Transform)
- Mel Spectrogram
- CQT (Constant-Q Transform)
- Chromagram
- MFCC (Mel-Frequency Cepstral Coefficients)
- VQT (Variable-Q Transform)

Author: Audio TF Converter Team
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Audio TF Converter Team"

from .core.signal_processor import SignalProcessor
from .core.batch_processor import BatchProcessor
from .transforms.transform_engine import TransformEngine
from .utils.image_generator import ImageGenerator
from .utils.config_manager import ConfigManager

__all__ = [
    'SignalProcessor',
    'BatchProcessor',
    'TransformEngine',
    'ImageGenerator',
    'ConfigManager'
]
