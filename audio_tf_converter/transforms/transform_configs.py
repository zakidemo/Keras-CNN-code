"""
Transform Configuration Classes
================================

Dataclasses for configuring various time-frequency transforms.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Union
from enum import Enum, auto


class TransformType(Enum):
    """Available transform types."""
    STFT = auto()
    MEL = auto()
    CQT = auto()
    CHROMA = auto()
    CHROMA_CQT = auto()
    CHROMA_STFT = auto()
    MFCC = auto()
    VQT = auto()
    SPECTRAL_CONTRAST = auto()
    TONNETZ = auto()
    TEMPOGRAM = auto()


class WindowType(Enum):
    """Window function types."""
    HANN = 'hann'
    HAMMING = 'hamming'
    BLACKMAN = 'blackman'
    BARTLETT = 'bartlett'
    KAISER = 'kaiser'
    RECTANGULAR = 'rectangular'
    TRIANGULAR = 'triangular'
    GAUSSIAN = 'gaussian'
    BLACKMANHARRIS = 'blackmanharris'
    BOHMAN = 'bohman'
    NUTTALL = 'nuttall'
    FLATTOP = 'flattop'


class ScaleType(Enum):
    """Amplitude scale types."""
    LINEAR = 'linear'
    LOG = 'log'
    DB = 'db'
    POWER = 'power'


@dataclass
class BaseTransformConfig:
    """Base configuration for all transforms."""
    n_fft: int = 2048
    hop_length: Optional[int] = None  # Defaults to n_fft // 4
    win_length: Optional[int] = None  # Defaults to n_fft
    window: str = 'hann'
    center: bool = True
    pad_mode: str = 'constant'

    # Output options
    power: float = 2.0  # 1 for magnitude, 2 for power
    scale: str = 'db'  # 'linear', 'log', 'db'
    ref: float = 1.0  # Reference for dB conversion
    amin: float = 1e-10  # Minimum amplitude for log/dB
    top_db: Optional[float] = 80.0  # Dynamic range in dB

    def __post_init__(self):
        if self.hop_length is None:
            self.hop_length = self.n_fft // 4
        if self.win_length is None:
            self.win_length = self.n_fft


@dataclass
class STFTConfig(BaseTransformConfig):
    """Configuration for Short-Time Fourier Transform."""
    transform_type: TransformType = field(default=TransformType.STFT, init=False)

    # Frequency range
    fmin: Optional[float] = None  # Minimum frequency to display
    fmax: Optional[float] = None  # Maximum frequency to display


@dataclass
class MelConfig(BaseTransformConfig):
    """Configuration for Mel Spectrogram."""
    transform_type: TransformType = field(default=TransformType.MEL, init=False)

    n_mels: int = 128  # Number of mel bands
    fmin: float = 0.0  # Minimum frequency
    fmax: Optional[float] = None  # Maximum frequency (defaults to sr/2)
    htk: bool = False  # Use HTK formula
    norm: Optional[str] = 'slaney'  # Normalize mel filters ('slaney' or None)


@dataclass
class CQTConfig:
    """Configuration for Constant-Q Transform."""
    transform_type: TransformType = field(default=TransformType.CQT, init=False)

    hop_length: int = 512
    fmin: Optional[float] = None  # Defaults to C1 (~32.70 Hz)
    n_bins: int = 84  # Number of frequency bins
    bins_per_octave: int = 12  # Bins per octave
    tuning: float = 0.0  # Tuning offset in fractions of a bin
    filter_scale: float = 1.0  # Filter scale factor
    norm: float = 1.0  # Normalization
    sparsity: float = 0.01  # Sparsity threshold
    window: str = 'hann'
    scale: bool = True  # Scale by sqrt(len(filter))
    pad_mode: str = 'constant'

    # Output options
    power: float = 2.0
    scale_type: str = 'db'
    ref: float = 1.0
    amin: float = 1e-10
    top_db: Optional[float] = 80.0


@dataclass
class VQTConfig:
    """Configuration for Variable-Q Transform."""
    transform_type: TransformType = field(default=TransformType.VQT, init=False)

    hop_length: int = 512
    fmin: Optional[float] = None  # Defaults to C1
    n_bins: int = 84
    gamma: Optional[float] = None  # Bandwidth offset
    bins_per_octave: int = 12
    tuning: float = 0.0
    filter_scale: float = 1.0
    norm: float = 1.0
    sparsity: float = 0.01
    window: str = 'hann'
    pad_mode: str = 'constant'

    # Output options
    power: float = 2.0
    scale_type: str = 'db'
    ref: float = 1.0
    amin: float = 1e-10
    top_db: Optional[float] = 80.0


@dataclass
class ChromaConfig:
    """Configuration for Chromagram."""
    transform_type: TransformType = field(default=TransformType.CHROMA, init=False)

    # Method
    method: str = 'stft'  # 'stft', 'cqt', 'cens'

    # Common parameters
    hop_length: int = 512
    n_chroma: int = 12  # Number of chroma bins
    tuning: Optional[float] = None  # Auto-detect if None

    # STFT-based parameters
    n_fft: int = 2048
    win_length: Optional[int] = None
    window: str = 'hann'
    center: bool = True

    # CQT-based parameters
    fmin: Optional[float] = None
    n_octaves: int = 7
    bins_per_octave: int = 36

    # CENS parameters (for chroma_cens)
    win_len_smooth: Optional[int] = 41  # Smoothing window
    norm: Optional[int] = 2  # Norm for CENS

    # Output
    threshold: float = 0.0  # Threshold for binarization


@dataclass
class MFCCConfig:
    """Configuration for Mel-Frequency Cepstral Coefficients."""
    transform_type: TransformType = field(default=TransformType.MFCC, init=False)

    # MFCC specific
    n_mfcc: int = 13  # Number of MFCCs
    dct_type: int = 2  # DCT type (1, 2, 3)
    norm: Optional[str] = 'ortho'  # DCT normalization
    lifter: int = 0  # Liftering coefficient

    # Mel spectrogram parameters
    n_fft: int = 2048
    hop_length: int = 512
    win_length: Optional[int] = None
    window: str = 'hann'
    center: bool = True
    pad_mode: str = 'constant'
    n_mels: int = 128
    fmin: float = 0.0
    fmax: Optional[float] = None
    htk: bool = False

    # Include deltas
    include_delta: bool = False
    include_delta2: bool = False
    delta_width: int = 9


@dataclass
class SpectralContrastConfig:
    """Configuration for Spectral Contrast."""
    transform_type: TransformType = field(default=TransformType.SPECTRAL_CONTRAST, init=False)

    n_fft: int = 2048
    hop_length: int = 512
    win_length: Optional[int] = None
    window: str = 'hann'
    center: bool = True
    pad_mode: str = 'constant'

    n_bands: int = 6  # Number of frequency bands
    fmin: float = 200.0  # Minimum frequency
    quantile: float = 0.02  # Quantile for peak/valley detection
    linear: bool = False  # Use linear frequency scale


@dataclass
class TonnetzConfig:
    """Configuration for Tonnetz representation."""
    transform_type: TransformType = field(default=TransformType.TONNETZ, init=False)

    # Chroma parameters (tonnetz is derived from chroma)
    hop_length: int = 512
    n_fft: int = 2048
    win_length: Optional[int] = None
    window: str = 'hann'
    center: bool = True

    # CQT alternative
    use_cqt: bool = False
    fmin: Optional[float] = None


@dataclass
class TempogramConfig:
    """Configuration for Tempogram."""
    transform_type: TransformType = field(default=TransformType.TEMPOGRAM, init=False)

    hop_length: int = 512
    win_length: int = 384  # Window length for tempogram
    center: bool = True

    # Tempogram type
    method: str = 'fourier'  # 'fourier' or 'autocorr'

    # For autocorrelation tempogram
    max_tempo: float = 320.0
    std_bpm: float = 1.0

    # Onset detection parameters
    onset_hop_length: Optional[int] = None

    # Output options
    normalize: bool = False


# Preset configurations
PRESETS = {
    'speech': {
        'stft': STFTConfig(n_fft=512, hop_length=128),
        'mel': MelConfig(n_fft=512, hop_length=128, n_mels=80, fmin=80, fmax=7600),
        'mfcc': MFCCConfig(n_mfcc=13, n_fft=512, hop_length=128)
    },
    'music': {
        'stft': STFTConfig(n_fft=2048, hop_length=512),
        'mel': MelConfig(n_fft=2048, hop_length=512, n_mels=128),
        'cqt': CQTConfig(hop_length=512, n_bins=84, bins_per_octave=12),
        'chroma': ChromaConfig(method='cqt', hop_length=512)
    },
    'high_resolution': {
        'stft': STFTConfig(n_fft=4096, hop_length=256),
        'mel': MelConfig(n_fft=4096, hop_length=256, n_mels=256),
        'cqt': CQTConfig(hop_length=256, n_bins=168, bins_per_octave=24)
    },
    'fast': {
        'stft': STFTConfig(n_fft=1024, hop_length=512),
        'mel': MelConfig(n_fft=1024, hop_length=512, n_mels=64),
        'cqt': CQTConfig(hop_length=1024, n_bins=48, bins_per_octave=12)
    }
}


def get_preset(name: str, transform_type: str) -> BaseTransformConfig:
    """
    Get a preset configuration.

    Args:
        name: Preset name ('speech', 'music', 'high_resolution', 'fast')
        transform_type: Transform type ('stft', 'mel', 'cqt', etc.)

    Returns:
        Configuration object
    """
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}. Available: {list(PRESETS.keys())}")

    preset = PRESETS[name]
    if transform_type not in preset:
        raise ValueError(
            f"Transform '{transform_type}' not available in preset '{name}'. "
            f"Available: {list(preset.keys())}"
        )

    return preset[transform_type]
