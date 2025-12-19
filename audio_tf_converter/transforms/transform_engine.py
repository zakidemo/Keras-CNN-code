"""
Transform Engine Module
========================

Main engine for computing time-frequency representations.
"""

import numpy as np
from typing import Optional, Union, Tuple, Dict, Any
from pathlib import Path
from dataclasses import asdict

from .transform_configs import (
    TransformType,
    STFTConfig,
    MelConfig,
    CQTConfig,
    VQTConfig,
    ChromaConfig,
    MFCCConfig,
    SpectralContrastConfig,
    TonnetzConfig,
    TempogramConfig,
    BaseTransformConfig
)


class TransformEngine:
    """
    Engine for computing various time-frequency representations.

    Supports:
    - STFT (Short-Time Fourier Transform)
    - Mel Spectrogram
    - CQT (Constant-Q Transform)
    - VQT (Variable-Q Transform)
    - Chromagram (STFT, CQT, CENS variants)
    - MFCC (Mel-Frequency Cepstral Coefficients)
    - Spectral Contrast
    - Tonnetz
    - Tempogram

    Example:
        >>> engine = TransformEngine()
        >>> mel_config = MelConfig(n_mels=128, n_fft=2048)
        >>> spectrogram = engine.mel_spectrogram(audio_data, sr, mel_config)
    """

    def __init__(self):
        """Initialize the transform engine."""
        self._librosa = None
        self._scipy = None

    def _import_librosa(self):
        """Lazy import of librosa."""
        if self._librosa is None:
            try:
                import librosa
                self._librosa = librosa
            except ImportError:
                raise ImportError(
                    "librosa is required. Install with: pip install librosa"
                )
        return self._librosa

    def _import_scipy(self):
        """Lazy import of scipy."""
        if self._scipy is None:
            try:
                import scipy.signal
                self._scipy = scipy
            except ImportError:
                raise ImportError(
                    "scipy is required. Install with: pip install scipy"
                )
        return self._scipy

    def _to_db(
        self,
        S: np.ndarray,
        ref: float = 1.0,
        amin: float = 1e-10,
        top_db: Optional[float] = 80.0
    ) -> np.ndarray:
        """Convert amplitude/power spectrogram to dB scale."""
        librosa = self._import_librosa()
        return librosa.amplitude_to_db(S, ref=ref, amin=amin, top_db=top_db)

    def _power_to_db(
        self,
        S: np.ndarray,
        ref: float = 1.0,
        amin: float = 1e-10,
        top_db: Optional[float] = 80.0
    ) -> np.ndarray:
        """Convert power spectrogram to dB scale."""
        librosa = self._import_librosa()
        return librosa.power_to_db(S, ref=ref, amin=amin, top_db=top_db)

    def stft(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[STFTConfig] = None
    ) -> np.ndarray:
        """
        Compute Short-Time Fourier Transform.

        Args:
            y: Audio signal
            sr: Sample rate
            config: STFT configuration

        Returns:
            STFT magnitude/power spectrogram
        """
        if config is None:
            config = STFTConfig()

        librosa = self._import_librosa()

        # Compute STFT
        S = librosa.stft(
            y,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=config.window,
            center=config.center,
            pad_mode=config.pad_mode
        )

        # Get magnitude or power
        if config.power == 1:
            S = np.abs(S)
        else:
            S = np.abs(S) ** config.power

        # Apply frequency range if specified
        if config.fmin is not None or config.fmax is not None:
            freqs = librosa.fft_frequencies(sr=sr, n_fft=config.n_fft)
            fmin = config.fmin or 0
            fmax = config.fmax or sr / 2
            mask = (freqs >= fmin) & (freqs <= fmax)
            S = S[mask, :]

        # Convert to dB if requested
        if config.scale == 'db':
            if config.power == 1:
                S = self._to_db(S, ref=config.ref, amin=config.amin, top_db=config.top_db)
            else:
                S = self._power_to_db(S, ref=config.ref, amin=config.amin, top_db=config.top_db)
        elif config.scale == 'log':
            S = np.log(S + config.amin)

        return S

    def mel_spectrogram(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[MelConfig] = None
    ) -> np.ndarray:
        """
        Compute Mel spectrogram.

        Args:
            y: Audio signal
            sr: Sample rate
            config: Mel configuration

        Returns:
            Mel spectrogram
        """
        if config is None:
            config = MelConfig()

        librosa = self._import_librosa()

        # Compute mel spectrogram
        S = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=config.window,
            center=config.center,
            pad_mode=config.pad_mode,
            power=config.power,
            n_mels=config.n_mels,
            fmin=config.fmin,
            fmax=config.fmax,
            htk=config.htk,
            norm=config.norm
        )

        # Convert to dB if requested
        if config.scale == 'db':
            S = self._power_to_db(S, ref=config.ref, amin=config.amin, top_db=config.top_db)
        elif config.scale == 'log':
            S = np.log(S + config.amin)

        return S

    def cqt(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[CQTConfig] = None
    ) -> np.ndarray:
        """
        Compute Constant-Q Transform.

        Args:
            y: Audio signal
            sr: Sample rate
            config: CQT configuration

        Returns:
            CQT spectrogram
        """
        if config is None:
            config = CQTConfig()

        librosa = self._import_librosa()

        # Compute CQT
        C = librosa.cqt(
            y,
            sr=sr,
            hop_length=config.hop_length,
            fmin=config.fmin,
            n_bins=config.n_bins,
            bins_per_octave=config.bins_per_octave,
            tuning=config.tuning,
            filter_scale=config.filter_scale,
            norm=config.norm,
            sparsity=config.sparsity,
            window=config.window,
            scale=config.scale,
            pad_mode=config.pad_mode
        )

        # Get magnitude or power
        if config.power == 1:
            C = np.abs(C)
        else:
            C = np.abs(C) ** config.power

        # Convert to dB if requested
        if config.scale_type == 'db':
            if config.power == 1:
                C = self._to_db(C, ref=config.ref, amin=config.amin, top_db=config.top_db)
            else:
                C = self._power_to_db(C, ref=config.ref, amin=config.amin, top_db=config.top_db)
        elif config.scale_type == 'log':
            C = np.log(C + config.amin)

        return C

    def vqt(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[VQTConfig] = None
    ) -> np.ndarray:
        """
        Compute Variable-Q Transform.

        Args:
            y: Audio signal
            sr: Sample rate
            config: VQT configuration

        Returns:
            VQT spectrogram
        """
        if config is None:
            config = VQTConfig()

        librosa = self._import_librosa()

        # Compute VQT
        V = librosa.vqt(
            y,
            sr=sr,
            hop_length=config.hop_length,
            fmin=config.fmin,
            n_bins=config.n_bins,
            gamma=config.gamma,
            bins_per_octave=config.bins_per_octave,
            tuning=config.tuning,
            filter_scale=config.filter_scale,
            norm=config.norm,
            sparsity=config.sparsity,
            window=config.window,
            pad_mode=config.pad_mode
        )

        # Get magnitude or power
        if config.power == 1:
            V = np.abs(V)
        else:
            V = np.abs(V) ** config.power

        # Convert to dB if requested
        if config.scale_type == 'db':
            if config.power == 1:
                V = self._to_db(V, ref=config.ref, amin=config.amin, top_db=config.top_db)
            else:
                V = self._power_to_db(V, ref=config.ref, amin=config.amin, top_db=config.top_db)
        elif config.scale_type == 'log':
            V = np.log(V + config.amin)

        return V

    def chromagram(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[ChromaConfig] = None
    ) -> np.ndarray:
        """
        Compute Chromagram.

        Args:
            y: Audio signal
            sr: Sample rate
            config: Chroma configuration

        Returns:
            Chromagram
        """
        if config is None:
            config = ChromaConfig()

        librosa = self._import_librosa()

        if config.method == 'stft':
            C = librosa.feature.chroma_stft(
                y=y,
                sr=sr,
                n_fft=config.n_fft,
                hop_length=config.hop_length,
                win_length=config.win_length,
                window=config.window,
                center=config.center,
                n_chroma=config.n_chroma,
                tuning=config.tuning
            )
        elif config.method == 'cqt':
            C = librosa.feature.chroma_cqt(
                y=y,
                sr=sr,
                hop_length=config.hop_length,
                fmin=config.fmin,
                n_chroma=config.n_chroma,
                n_octaves=config.n_octaves,
                bins_per_octave=config.bins_per_octave,
                tuning=config.tuning
            )
        elif config.method == 'cens':
            C = librosa.feature.chroma_cens(
                y=y,
                sr=sr,
                hop_length=config.hop_length,
                fmin=config.fmin,
                n_chroma=config.n_chroma,
                n_octaves=config.n_octaves,
                bins_per_octave=config.bins_per_octave,
                tuning=config.tuning,
                win_len_smooth=config.win_len_smooth,
                norm=config.norm
            )
        else:
            raise ValueError(f"Unknown chroma method: {config.method}")

        # Apply threshold if specified
        if config.threshold > 0:
            C = np.where(C > config.threshold, C, 0)

        return C

    def mfcc(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[MFCCConfig] = None
    ) -> np.ndarray:
        """
        Compute Mel-Frequency Cepstral Coefficients.

        Args:
            y: Audio signal
            sr: Sample rate
            config: MFCC configuration

        Returns:
            MFCCs (optionally with deltas)
        """
        if config is None:
            config = MFCCConfig()

        librosa = self._import_librosa()

        # Compute MFCCs
        mfccs = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=config.n_mfcc,
            dct_type=config.dct_type,
            norm=config.norm,
            lifter=config.lifter,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=config.window,
            center=config.center,
            pad_mode=config.pad_mode,
            n_mels=config.n_mels,
            fmin=config.fmin,
            fmax=config.fmax,
            htk=config.htk
        )

        # Add deltas if requested
        features = [mfccs]

        if config.include_delta:
            delta = librosa.feature.delta(mfccs, width=config.delta_width)
            features.append(delta)

        if config.include_delta2:
            delta2 = librosa.feature.delta(mfccs, order=2, width=config.delta_width)
            features.append(delta2)

        if len(features) > 1:
            return np.vstack(features)

        return mfccs

    def spectral_contrast(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[SpectralContrastConfig] = None
    ) -> np.ndarray:
        """
        Compute Spectral Contrast.

        Args:
            y: Audio signal
            sr: Sample rate
            config: Spectral contrast configuration

        Returns:
            Spectral contrast
        """
        if config is None:
            config = SpectralContrastConfig()

        librosa = self._import_librosa()

        # Compute STFT first
        S = np.abs(librosa.stft(
            y,
            n_fft=config.n_fft,
            hop_length=config.hop_length,
            win_length=config.win_length,
            window=config.window,
            center=config.center,
            pad_mode=config.pad_mode
        ))

        # Compute spectral contrast
        contrast = librosa.feature.spectral_contrast(
            S=S,
            sr=sr,
            n_bands=config.n_bands,
            fmin=config.fmin,
            quantile=config.quantile,
            linear=config.linear
        )

        return contrast

    def tonnetz(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[TonnetzConfig] = None
    ) -> np.ndarray:
        """
        Compute Tonnetz representation.

        Args:
            y: Audio signal
            sr: Sample rate
            config: Tonnetz configuration

        Returns:
            Tonnetz features
        """
        if config is None:
            config = TonnetzConfig()

        librosa = self._import_librosa()

        # Compute tonnetz
        tonnetz = librosa.feature.tonnetz(
            y=y,
            sr=sr
        )

        return tonnetz

    def tempogram(
        self,
        y: np.ndarray,
        sr: int,
        config: Optional[TempogramConfig] = None
    ) -> np.ndarray:
        """
        Compute Tempogram.

        Args:
            y: Audio signal
            sr: Sample rate
            config: Tempogram configuration

        Returns:
            Tempogram
        """
        if config is None:
            config = TempogramConfig()

        librosa = self._import_librosa()

        # Compute onset envelope first
        onset_env = librosa.onset.onset_strength(
            y=y,
            sr=sr,
            hop_length=config.onset_hop_length or config.hop_length
        )

        if config.method == 'fourier':
            tgram = librosa.feature.fourier_tempogram(
                onset_envelope=onset_env,
                sr=sr,
                hop_length=config.hop_length,
                win_length=config.win_length
            )
            # Return magnitude
            tgram = np.abs(tgram)
        else:  # autocorrelation
            tgram = librosa.feature.tempogram(
                onset_envelope=onset_env,
                sr=sr,
                hop_length=config.hop_length,
                win_length=config.win_length,
                center=config.center
            )

        if config.normalize:
            tgram = librosa.util.normalize(tgram, axis=0)

        return tgram

    def compute(
        self,
        y: np.ndarray,
        sr: int,
        transform_type: Union[str, TransformType],
        config: Optional[Any] = None
    ) -> np.ndarray:
        """
        Compute any transform by type.

        Args:
            y: Audio signal
            sr: Sample rate
            transform_type: Type of transform (string or TransformType enum)
            config: Transform configuration

        Returns:
            Computed representation
        """
        # Convert string to enum if necessary
        if isinstance(transform_type, str):
            transform_type = TransformType[transform_type.upper()]

        # Dispatch to appropriate method
        dispatch = {
            TransformType.STFT: (self.stft, STFTConfig),
            TransformType.MEL: (self.mel_spectrogram, MelConfig),
            TransformType.CQT: (self.cqt, CQTConfig),
            TransformType.VQT: (self.vqt, VQTConfig),
            TransformType.CHROMA: (self.chromagram, ChromaConfig),
            TransformType.CHROMA_STFT: (self.chromagram, ChromaConfig),
            TransformType.CHROMA_CQT: (self.chromagram, ChromaConfig),
            TransformType.MFCC: (self.mfcc, MFCCConfig),
            TransformType.SPECTRAL_CONTRAST: (self.spectral_contrast, SpectralContrastConfig),
            TransformType.TONNETZ: (self.tonnetz, TonnetzConfig),
            TransformType.TEMPOGRAM: (self.tempogram, TempogramConfig)
        }

        if transform_type not in dispatch:
            raise ValueError(f"Unknown transform type: {transform_type}")

        func, default_config_class = dispatch[transform_type]

        if config is None:
            config = default_config_class()

        return func(y, sr, config)

    def compute_multiple(
        self,
        y: np.ndarray,
        sr: int,
        transforms: Dict[str, Any]
    ) -> Dict[str, np.ndarray]:
        """
        Compute multiple transforms at once.

        Args:
            y: Audio signal
            sr: Sample rate
            transforms: Dictionary mapping transform names to configs

        Returns:
            Dictionary mapping transform names to results

        Example:
            >>> results = engine.compute_multiple(y, sr, {
            ...     'mel': MelConfig(n_mels=128),
            ...     'mfcc': MFCCConfig(n_mfcc=13),
            ...     'chroma': ChromaConfig(method='cqt')
            ... })
        """
        results = {}
        for name, config in transforms.items():
            if isinstance(config, tuple):
                transform_type, cfg = config
            else:
                # Infer transform type from config class name
                cfg = config
                transform_type = name

            results[name] = self.compute(y, sr, transform_type, cfg)

        return results

    @staticmethod
    def get_available_transforms() -> list:
        """Get list of available transform types."""
        return [t.name for t in TransformType]

    @staticmethod
    def get_time_frames(n_samples: int, sr: int, hop_length: int) -> np.ndarray:
        """Get time values for each frame."""
        import librosa
        return librosa.frames_to_time(
            np.arange(n_samples // hop_length + 1),
            sr=sr,
            hop_length=hop_length
        )

    @staticmethod
    def get_frequencies(sr: int, n_fft: int) -> np.ndarray:
        """Get frequency values for STFT bins."""
        import librosa
        return librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    @staticmethod
    def get_mel_frequencies(n_mels: int, fmin: float, fmax: float) -> np.ndarray:
        """Get center frequencies for mel bands."""
        import librosa
        return librosa.mel_frequencies(n_mels=n_mels, fmin=fmin, fmax=fmax)
