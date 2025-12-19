"""
Configuration Manager Module
=============================

Handles saving, loading, and managing configurations.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, Union, List
from dataclasses import dataclass, asdict, fields
import copy


@dataclass
class ProjectConfig:
    """Complete project configuration."""
    # Paths
    input_dir: str = ""
    output_dir: str = ""

    # Processing
    sample_rate: int = 22050
    mono: bool = True
    normalize: bool = True

    # Transform
    transform_type: str = "mel"
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    n_mfcc: int = 13
    n_cqt_bins: int = 84
    fmin: float = 0.0
    fmax: Optional[float] = None

    # Image
    image_width: int = 800
    image_height: int = 600
    image_dpi: int = 100
    colormap: str = "viridis"
    image_format: str = "png"
    show_axes: bool = True
    show_colorbar: bool = True

    # Batch
    recursive: bool = True
    max_workers: int = 4
    file_patterns: List[str] = None

    def __post_init__(self):
        if self.file_patterns is None:
            self.file_patterns = ['*.wav', '*.mp3', '*.flac']


class ConfigManager:
    """
    Manager for saving and loading configurations.

    Features:
    - Save/load JSON configurations
    - Configuration presets
    - Configuration validation
    - Recent configurations history

    Example:
        >>> config_mgr = ConfigManager()
        >>> config = ProjectConfig(input_dir="audio/", transform_type="mel")
        >>> config_mgr.save(config, "my_config.json")
        >>> loaded = config_mgr.load("my_config.json")
    """

    DEFAULT_CONFIG_DIR = Path.home() / '.audio_tf_converter'
    RECENT_FILE = 'recent_configs.json'
    MAX_RECENT = 10

    def __init__(self, config_dir: Optional[Union[str, Path]] = None):
        """
        Initialize the configuration manager.

        Args:
            config_dir: Directory for storing configurations
        """
        self.config_dir = Path(config_dir) if config_dir else self.DEFAULT_CONFIG_DIR
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self._presets: Dict[str, ProjectConfig] = self._init_presets()
        self._recent: List[str] = self._load_recent()

    def _init_presets(self) -> Dict[str, ProjectConfig]:
        """Initialize default presets."""
        return {
            'speech': ProjectConfig(
                sample_rate=16000,
                transform_type='mel',
                n_fft=512,
                hop_length=128,
                n_mels=80,
                fmin=80,
                fmax=7600,
                image_width=800,
                image_height=400,
                colormap='viridis'
            ),
            'music': ProjectConfig(
                sample_rate=22050,
                transform_type='mel',
                n_fft=2048,
                hop_length=512,
                n_mels=128,
                image_width=1024,
                image_height=512,
                colormap='magma'
            ),
            'music_cqt': ProjectConfig(
                sample_rate=22050,
                transform_type='cqt',
                hop_length=512,
                n_cqt_bins=84,
                image_width=1024,
                image_height=512,
                colormap='inferno'
            ),
            'high_resolution': ProjectConfig(
                sample_rate=44100,
                transform_type='stft',
                n_fft=4096,
                hop_length=256,
                image_width=1920,
                image_height=1080,
                image_dpi=150,
                colormap='viridis'
            ),
            'mfcc_analysis': ProjectConfig(
                sample_rate=22050,
                transform_type='mfcc',
                n_fft=2048,
                hop_length=512,
                n_mfcc=13,
                n_mels=128,
                image_width=800,
                image_height=300,
                colormap='coolwarm'
            ),
            'chromagram': ProjectConfig(
                sample_rate=22050,
                transform_type='chroma',
                hop_length=512,
                image_width=800,
                image_height=300,
                colormap='plasma'
            )
        }

    def save(
        self,
        config: Union[ProjectConfig, Dict[str, Any]],
        filename: Union[str, Path],
        add_to_recent: bool = True
    ) -> Path:
        """
        Save configuration to a JSON file.

        Args:
            config: Configuration to save
            filename: Filename or path
            add_to_recent: Add to recent configurations list

        Returns:
            Path to saved file
        """
        if isinstance(config, ProjectConfig):
            config_dict = asdict(config)
        else:
            config_dict = config

        # Ensure path
        if not Path(filename).is_absolute():
            filepath = self.config_dir / filename
        else:
            filepath = Path(filename)

        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)

        if add_to_recent:
            self._add_recent(str(filepath))

        return filepath

    def load(self, filename: Union[str, Path]) -> ProjectConfig:
        """
        Load configuration from a JSON file.

        Args:
            filename: Filename or path

        Returns:
            ProjectConfig object
        """
        if not Path(filename).is_absolute():
            filepath = self.config_dir / filename
        else:
            filepath = Path(filename)

        if not filepath.exists():
            raise FileNotFoundError(f"Configuration not found: {filepath}")

        with open(filepath, 'r') as f:
            config_dict = json.load(f)

        # Handle missing fields with defaults
        default_config = ProjectConfig()
        for field in fields(ProjectConfig):
            if field.name not in config_dict:
                config_dict[field.name] = getattr(default_config, field.name)

        return ProjectConfig(**config_dict)

    def load_dict(self, filename: Union[str, Path]) -> Dict[str, Any]:
        """Load configuration as a dictionary."""
        if not Path(filename).is_absolute():
            filepath = self.config_dir / filename
        else:
            filepath = Path(filename)

        with open(filepath, 'r') as f:
            return json.load(f)

    def get_preset(self, name: str) -> ProjectConfig:
        """
        Get a preset configuration.

        Args:
            name: Preset name

        Returns:
            ProjectConfig copy of the preset
        """
        if name not in self._presets:
            raise ValueError(
                f"Unknown preset: {name}. Available: {list(self._presets.keys())}"
            )
        return copy.deepcopy(self._presets[name])

    def list_presets(self) -> List[str]:
        """Get list of available presets."""
        return list(self._presets.keys())

    def add_preset(self, name: str, config: ProjectConfig):
        """Add a custom preset."""
        self._presets[name] = copy.deepcopy(config)

    def save_preset(self, name: str, config: ProjectConfig):
        """Save a preset to disk."""
        self.add_preset(name, config)
        preset_file = self.config_dir / 'presets.json'

        # Load existing presets
        if preset_file.exists():
            with open(preset_file, 'r') as f:
                presets = json.load(f)
        else:
            presets = {}

        presets[name] = asdict(config)

        with open(preset_file, 'w') as f:
            json.dump(presets, f, indent=2)

    def load_presets_from_disk(self):
        """Load custom presets from disk."""
        preset_file = self.config_dir / 'presets.json'
        if preset_file.exists():
            with open(preset_file, 'r') as f:
                presets = json.load(f)
            for name, config_dict in presets.items():
                self._presets[name] = ProjectConfig(**config_dict)

    def list_saved_configs(self) -> List[Path]:
        """List all saved configuration files."""
        return list(self.config_dir.glob('*.json'))

    def delete_config(self, filename: Union[str, Path]) -> bool:
        """Delete a configuration file."""
        if not Path(filename).is_absolute():
            filepath = self.config_dir / filename
        else:
            filepath = Path(filename)

        if filepath.exists():
            filepath.unlink()
            return True
        return False

    def _load_recent(self) -> List[str]:
        """Load recent configurations list."""
        recent_file = self.config_dir / self.RECENT_FILE
        if recent_file.exists():
            try:
                with open(recent_file, 'r') as f:
                    return json.load(f)
            except Exception:
                return []
        return []

    def _save_recent(self):
        """Save recent configurations list."""
        recent_file = self.config_dir / self.RECENT_FILE
        with open(recent_file, 'w') as f:
            json.dump(self._recent, f)

    def _add_recent(self, filepath: str):
        """Add a file to recent list."""
        # Remove if already exists
        if filepath in self._recent:
            self._recent.remove(filepath)

        # Add to front
        self._recent.insert(0, filepath)

        # Limit size
        self._recent = self._recent[:self.MAX_RECENT]

        self._save_recent()

    def get_recent(self) -> List[str]:
        """Get list of recent configurations."""
        return self._recent.copy()

    def clear_recent(self):
        """Clear recent configurations list."""
        self._recent.clear()
        self._save_recent()

    @staticmethod
    def validate_config(config: ProjectConfig) -> List[str]:
        """
        Validate a configuration.

        Args:
            config: Configuration to validate

        Returns:
            List of validation errors (empty if valid)
        """
        errors = []

        # Validate paths
        if config.input_dir and not Path(config.input_dir).exists():
            errors.append(f"Input directory does not exist: {config.input_dir}")

        # Validate numeric ranges
        if config.sample_rate <= 0:
            errors.append("Sample rate must be positive")

        if config.n_fft <= 0:
            errors.append("n_fft must be positive")

        if config.hop_length <= 0:
            errors.append("hop_length must be positive")

        if config.hop_length > config.n_fft:
            errors.append("hop_length should not exceed n_fft")

        if config.n_mels <= 0:
            errors.append("n_mels must be positive")

        if config.n_mfcc <= 0:
            errors.append("n_mfcc must be positive")

        if config.image_width <= 0 or config.image_height <= 0:
            errors.append("Image dimensions must be positive")

        if config.image_dpi <= 0:
            errors.append("DPI must be positive")

        if config.max_workers <= 0:
            errors.append("max_workers must be positive")

        # Validate transform type
        valid_transforms = ['stft', 'mel', 'cqt', 'vqt', 'chroma', 'mfcc',
                           'spectral_contrast', 'tonnetz', 'tempogram']
        if config.transform_type.lower() not in valid_transforms:
            errors.append(f"Invalid transform type: {config.transform_type}")

        return errors

    def export_config(
        self,
        config: ProjectConfig,
        format: str = 'json'
    ) -> str:
        """
        Export configuration to string.

        Args:
            config: Configuration to export
            format: Export format ('json', 'yaml', 'python')

        Returns:
            Configuration as string
        """
        config_dict = asdict(config)

        if format == 'json':
            return json.dumps(config_dict, indent=2)
        elif format == 'yaml':
            try:
                import yaml
                return yaml.dump(config_dict, default_flow_style=False)
            except ImportError:
                raise ImportError("PyYAML required for YAML export")
        elif format == 'python':
            lines = ["ProjectConfig("]
            for key, value in config_dict.items():
                lines.append(f"    {key}={repr(value)},")
            lines.append(")")
            return "\n".join(lines)
        else:
            raise ValueError(f"Unknown format: {format}")

    def import_config(
        self,
        config_str: str,
        format: str = 'json'
    ) -> ProjectConfig:
        """
        Import configuration from string.

        Args:
            config_str: Configuration string
            format: Format ('json', 'yaml')

        Returns:
            ProjectConfig object
        """
        if format == 'json':
            config_dict = json.loads(config_str)
        elif format == 'yaml':
            try:
                import yaml
                config_dict = yaml.safe_load(config_str)
            except ImportError:
                raise ImportError("PyYAML required for YAML import")
        else:
            raise ValueError(f"Unknown format: {format}")

        return ProjectConfig(**config_dict)
