"""
Signal Processor Module
=======================

Handles loading, preprocessing, and analyzing audio signals from various formats.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union, List
from dataclasses import dataclass, field
import warnings


@dataclass
class AudioSignal:
    """Container for audio signal data and metadata."""
    data: np.ndarray
    sample_rate: int
    duration: float
    channels: int
    file_path: Optional[str] = None
    file_format: Optional[str] = None

    @property
    def samples(self) -> int:
        """Total number of samples."""
        return len(self.data)

    def to_mono(self) -> 'AudioSignal':
        """Convert to mono if stereo."""
        if self.channels > 1 and len(self.data.shape) > 1:
            mono_data = np.mean(self.data, axis=0 if self.data.shape[0] <= 2 else 1)
            return AudioSignal(
                data=mono_data,
                sample_rate=self.sample_rate,
                duration=self.duration,
                channels=1,
                file_path=self.file_path,
                file_format=self.file_format
            )
        return self


@dataclass
class ProcessingConfig:
    """Configuration for signal processing."""
    target_sr: Optional[int] = None  # Target sample rate for resampling
    mono: bool = True  # Convert to mono
    normalize: bool = True  # Normalize amplitude
    trim_silence: bool = False  # Trim leading/trailing silence
    trim_threshold: float = 20.0  # Silence threshold in dB
    segment_duration: Optional[float] = None  # Segment into fixed durations
    pad_mode: str = 'constant'  # Padding mode for segmentation


class SignalProcessor:
    """
    Main class for loading and processing audio signals.

    Supports multiple audio formats:
    - WAV, FLAC, OGG, MP3, M4A, WMA
    - RAW/PCM data
    - NumPy arrays

    Example:
        >>> processor = SignalProcessor()
        >>> signal = processor.load("audio.wav")
        >>> processed = processor.process(signal, config)
    """

    SUPPORTED_FORMATS = {
        '.wav', '.wave', '.flac', '.ogg', '.mp3',
        '.m4a', '.aac', '.wma', '.aiff', '.aif',
        '.raw', '.pcm', '.npy'
    }

    def __init__(self, default_sr: int = 22050):
        """
        Initialize the signal processor.

        Args:
            default_sr: Default sample rate for loading audio
        """
        self.default_sr = default_sr
        self._librosa = None
        self._soundfile = None

    def _import_librosa(self):
        """Lazy import of librosa."""
        if self._librosa is None:
            try:
                import librosa
                self._librosa = librosa
            except ImportError:
                raise ImportError(
                    "librosa is required for audio processing. "
                    "Install it with: pip install librosa"
                )
        return self._librosa

    def _import_soundfile(self):
        """Lazy import of soundfile."""
        if self._soundfile is None:
            try:
                import soundfile as sf
                self._soundfile = sf
            except ImportError:
                raise ImportError(
                    "soundfile is required for audio I/O. "
                    "Install it with: pip install soundfile"
                )
        return self._soundfile

    def load(
        self,
        file_path: Union[str, Path],
        sr: Optional[int] = None,
        mono: bool = True,
        offset: float = 0.0,
        duration: Optional[float] = None
    ) -> AudioSignal:
        """
        Load an audio file.

        Args:
            file_path: Path to the audio file
            sr: Target sample rate (None to preserve original)
            mono: Convert to mono
            offset: Start reading at this time (seconds)
            duration: Only load this much audio (seconds)

        Returns:
            AudioSignal object containing the audio data and metadata
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        suffix = file_path.suffix.lower()

        if suffix not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format: {suffix}. "
                f"Supported: {', '.join(self.SUPPORTED_FORMATS)}"
            )

        # Handle NumPy files
        if suffix == '.npy':
            return self._load_numpy(file_path, sr or self.default_sr)

        # Handle RAW/PCM files
        if suffix in {'.raw', '.pcm'}:
            return self._load_raw(file_path, sr or self.default_sr)

        # Load using librosa for other formats
        librosa = self._import_librosa()

        try:
            data, sample_rate = librosa.load(
                str(file_path),
                sr=sr,
                mono=mono,
                offset=offset,
                duration=duration
            )
        except Exception as e:
            raise IOError(f"Failed to load audio file: {e}")

        channels = 1 if mono or len(data.shape) == 1 else data.shape[0]
        audio_duration = len(data) / sample_rate if channels == 1 else data.shape[1] / sample_rate

        return AudioSignal(
            data=data,
            sample_rate=sample_rate,
            duration=audio_duration,
            channels=channels,
            file_path=str(file_path),
            file_format=suffix[1:]  # Remove the dot
        )

    def _load_numpy(self, file_path: Path, sr: int) -> AudioSignal:
        """Load audio from NumPy file."""
        data = np.load(str(file_path))

        if data.dtype not in [np.float32, np.float64]:
            data = data.astype(np.float32)
            if data.max() > 1.0:
                data = data / 32768.0  # Assume 16-bit integer

        channels = 1 if len(data.shape) == 1 else data.shape[0]
        duration = len(data) / sr if channels == 1 else data.shape[1] / sr

        return AudioSignal(
            data=data,
            sample_rate=sr,
            duration=duration,
            channels=channels,
            file_path=str(file_path),
            file_format='npy'
        )

    def _load_raw(self, file_path: Path, sr: int, dtype: str = 'int16') -> AudioSignal:
        """Load raw PCM audio data."""
        data = np.fromfile(str(file_path), dtype=dtype)

        # Convert to float
        if dtype == 'int16':
            data = data.astype(np.float32) / 32768.0
        elif dtype == 'int32':
            data = data.astype(np.float32) / 2147483648.0

        duration = len(data) / sr

        return AudioSignal(
            data=data,
            sample_rate=sr,
            duration=duration,
            channels=1,
            file_path=str(file_path),
            file_format='raw'
        )

    def from_array(
        self,
        data: np.ndarray,
        sr: int,
        normalize: bool = False
    ) -> AudioSignal:
        """
        Create AudioSignal from numpy array.

        Args:
            data: Audio data as numpy array
            sr: Sample rate
            normalize: Whether to normalize the amplitude

        Returns:
            AudioSignal object
        """
        if normalize:
            max_val = np.abs(data).max()
            if max_val > 0:
                data = data / max_val

        channels = 1 if len(data.shape) == 1 else data.shape[0]
        duration = len(data) / sr if channels == 1 else data.shape[1] / sr

        return AudioSignal(
            data=data.astype(np.float32),
            sample_rate=sr,
            duration=duration,
            channels=channels
        )

    def process(
        self,
        signal: AudioSignal,
        config: Optional[ProcessingConfig] = None
    ) -> AudioSignal:
        """
        Apply processing pipeline to an audio signal.

        Args:
            signal: Input AudioSignal
            config: Processing configuration

        Returns:
            Processed AudioSignal
        """
        if config is None:
            config = ProcessingConfig()

        data = signal.data.copy()
        sr = signal.sample_rate

        librosa = self._import_librosa()

        # Convert to mono if requested
        if config.mono and signal.channels > 1:
            if len(data.shape) > 1:
                data = np.mean(data, axis=0)

        # Resample if target sample rate specified
        if config.target_sr is not None and config.target_sr != sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=config.target_sr)
            sr = config.target_sr

        # Normalize amplitude
        if config.normalize:
            max_val = np.abs(data).max()
            if max_val > 0:
                data = data / max_val

        # Trim silence
        if config.trim_silence:
            data, _ = librosa.effects.trim(data, top_db=config.trim_threshold)

        channels = 1 if len(data.shape) == 1 else data.shape[0]
        duration = len(data) / sr if channels == 1 else data.shape[1] / sr

        return AudioSignal(
            data=data,
            sample_rate=sr,
            duration=duration,
            channels=channels,
            file_path=signal.file_path,
            file_format=signal.file_format
        )

    def segment(
        self,
        signal: AudioSignal,
        segment_duration: float,
        overlap: float = 0.0,
        pad: bool = True,
        pad_mode: str = 'constant'
    ) -> List[AudioSignal]:
        """
        Segment audio into fixed-length chunks.

        Args:
            signal: Input AudioSignal
            segment_duration: Duration of each segment in seconds
            overlap: Overlap between segments (0.0 to 1.0)
            pad: Pad the last segment if shorter
            pad_mode: Padding mode ('constant', 'reflect', 'edge')

        Returns:
            List of AudioSignal segments
        """
        samples_per_segment = int(segment_duration * signal.sample_rate)
        hop_samples = int(samples_per_segment * (1 - overlap))

        segments = []
        data = signal.data

        start = 0
        while start < len(data):
            end = start + samples_per_segment
            segment_data = data[start:end]

            # Pad if necessary
            if len(segment_data) < samples_per_segment:
                if not pad:
                    break
                pad_width = samples_per_segment - len(segment_data)
                segment_data = np.pad(segment_data, (0, pad_width), mode=pad_mode)

            segments.append(AudioSignal(
                data=segment_data,
                sample_rate=signal.sample_rate,
                duration=segment_duration,
                channels=signal.channels,
                file_path=signal.file_path,
                file_format=signal.file_format
            ))

            start += hop_samples

        return segments

    def get_info(self, file_path: Union[str, Path]) -> dict:
        """
        Get audio file information without loading the full data.

        Args:
            file_path: Path to audio file

        Returns:
            Dictionary with file information
        """
        file_path = Path(file_path)
        sf = self._import_soundfile()

        try:
            info = sf.info(str(file_path))
            return {
                'duration': info.duration,
                'sample_rate': info.samplerate,
                'channels': info.channels,
                'frames': info.frames,
                'format': info.format,
                'subtype': info.subtype
            }
        except Exception:
            # Fallback: load a small portion to get info
            librosa = self._import_librosa()
            data, sr = librosa.load(str(file_path), sr=None, duration=0.1)
            return {
                'sample_rate': sr,
                'format': file_path.suffix[1:]
            }

    @classmethod
    def get_supported_formats(cls) -> List[str]:
        """Get list of supported audio formats."""
        return sorted(list(cls.SUPPORTED_FORMATS))
