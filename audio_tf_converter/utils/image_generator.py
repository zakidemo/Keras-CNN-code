"""
Image Generator Module
======================

Generates and saves spectrogram images with extensive customization options.
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union, List, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class ColorMap(Enum):
    """Available color maps."""
    VIRIDIS = 'viridis'
    PLASMA = 'plasma'
    INFERNO = 'inferno'
    MAGMA = 'magma'
    CIVIDIS = 'cividis'
    GRAY = 'gray'
    GRAY_R = 'gray_r'
    HOT = 'hot'
    HOT_R = 'hot_r'
    COOL = 'cool'
    JET = 'jet'
    RAINBOW = 'rainbow'
    SPECTRAL = 'Spectral'
    COOLWARM = 'coolwarm'
    BONE = 'bone'
    COPPER = 'copper'
    PINK = 'pink'
    TURBO = 'turbo'
    TWILIGHT = 'twilight'
    OCEAN = 'ocean'
    CUBEHELIX = 'cubehelix'


class ImageFormat(Enum):
    """Supported image formats."""
    PNG = 'png'
    JPEG = 'jpeg'
    JPG = 'jpg'
    TIFF = 'tiff'
    BMP = 'bmp'
    WEBP = 'webp'
    SVG = 'svg'
    PDF = 'pdf'
    EPS = 'eps'


@dataclass
class ImageConfig:
    """Configuration for image generation."""
    # Image dimensions
    width: int = 800  # Width in pixels
    height: int = 600  # Height in pixels
    dpi: int = 100  # Dots per inch

    # Color settings
    cmap: str = 'viridis'  # Color map
    vmin: Optional[float] = None  # Minimum value for color scaling
    vmax: Optional[float] = None  # Maximum value for color scaling
    normalize: bool = True  # Normalize values to [0, 1]

    # Appearance
    aspect: str = 'auto'  # Aspect ratio ('auto', 'equal', or float)
    interpolation: str = 'nearest'  # Interpolation method
    origin: str = 'lower'  # Origin position ('lower' or 'upper')

    # Axes and labels
    show_axes: bool = True
    show_colorbar: bool = True
    show_title: bool = True
    title: Optional[str] = None
    xlabel: Optional[str] = 'Time'
    ylabel: Optional[str] = 'Frequency'
    colorbar_label: Optional[str] = 'dB'

    # Font settings
    title_fontsize: int = 14
    label_fontsize: int = 12
    tick_fontsize: int = 10

    # Time/Frequency display
    show_time_axis: bool = True
    show_freq_axis: bool = True
    time_format: str = 's'  # 's' for seconds, 'ms' for milliseconds
    freq_format: str = 'Hz'  # 'Hz', 'kHz'

    # Border/padding
    tight_layout: bool = True
    pad_inches: float = 0.1

    # Output format
    format: str = 'png'
    quality: int = 95  # For JPEG
    transparent: bool = False
    facecolor: str = 'white'

    # Raw image options (no axes)
    raw_image: bool = False  # Save without axes, colorbar, etc.


@dataclass
class FigureStyle:
    """Style configuration for matplotlib figures."""
    style: str = 'default'  # matplotlib style
    font_family: str = 'sans-serif'
    grid: bool = False
    grid_alpha: float = 0.3
    spine_visible: bool = True
    background_color: str = 'white'


class ImageGenerator:
    """
    Generator for spectrogram images with extensive customization.

    Features:
    - Multiple color maps
    - Configurable dimensions and DPI
    - Optional axes, colorbar, title
    - Multiple output formats
    - Raw image mode (no decorations)
    - Time/frequency axis labeling

    Example:
        >>> generator = ImageGenerator()
        >>> config = ImageConfig(width=1024, height=512, cmap='magma')
        >>> generator.save(spectrogram, "output.png", sr=22050, config=config)
    """

    INTERPOLATION_METHODS = [
        'nearest', 'bilinear', 'bicubic', 'spline16', 'spline36',
        'hanning', 'hamming', 'hermite', 'kaiser', 'quadric',
        'catrom', 'gaussian', 'bessel', 'mitchell', 'sinc', 'lanczos'
    ]

    def __init__(self, default_config: Optional[ImageConfig] = None):
        """
        Initialize the image generator.

        Args:
            default_config: Default configuration for image generation
        """
        self.default_config = default_config or ImageConfig()
        self._plt = None
        self._librosa = None

    def _import_matplotlib(self):
        """Lazy import of matplotlib."""
        if self._plt is None:
            try:
                import matplotlib
                matplotlib.use('Agg')  # Non-interactive backend
                import matplotlib.pyplot as plt
                self._plt = plt
            except ImportError:
                raise ImportError(
                    "matplotlib is required. Install with: pip install matplotlib"
                )
        return self._plt

    def _import_librosa(self):
        """Lazy import of librosa for display utilities."""
        if self._librosa is None:
            try:
                import librosa
                import librosa.display
                self._librosa = librosa
            except ImportError:
                raise ImportError(
                    "librosa is required. Install with: pip install librosa"
                )
        return self._librosa

    def generate(
        self,
        data: np.ndarray,
        sr: Optional[int] = None,
        hop_length: Optional[int] = None,
        config: Optional[ImageConfig] = None,
        y_axis: Optional[str] = None,
        x_axis: Optional[str] = 'time',
        fmin: Optional[float] = None,
        fmax: Optional[float] = None
    ) -> 'Figure':
        """
        Generate a matplotlib figure from spectrogram data.

        Args:
            data: 2D spectrogram array
            sr: Sample rate (for time axis)
            hop_length: Hop length (for time axis)
            config: Image configuration
            y_axis: Y-axis type ('linear', 'log', 'mel', 'cqt_hz', etc.)
            x_axis: X-axis type ('time', 'frames', 'off')
            fmin: Minimum frequency for display
            fmax: Maximum frequency for display

        Returns:
            matplotlib Figure object
        """
        config = config or self.default_config
        plt = self._import_matplotlib()
        librosa = self._import_librosa()

        # Calculate figure size
        figsize = (config.width / config.dpi, config.height / config.dpi)

        # Create figure
        fig, ax = plt.subplots(figsize=figsize, dpi=config.dpi)

        # Set figure background
        fig.patch.set_facecolor(config.facecolor)
        if config.transparent:
            fig.patch.set_alpha(0)

        # Normalize data if requested
        if config.normalize and config.vmin is None and config.vmax is None:
            vmin, vmax = data.min(), data.max()
        else:
            vmin = config.vmin
            vmax = config.vmax

        if config.raw_image:
            # Raw image mode - no axes or decorations
            ax.axis('off')
            img = ax.imshow(
                data,
                aspect=config.aspect,
                origin=config.origin,
                cmap=config.cmap,
                interpolation=config.interpolation,
                vmin=vmin,
                vmax=vmax
            )
        else:
            # Use librosa's specshow for proper axis handling
            if sr is not None and hop_length is not None:
                img = librosa.display.specshow(
                    data,
                    sr=sr,
                    hop_length=hop_length,
                    x_axis=x_axis if config.show_time_axis else None,
                    y_axis=y_axis if config.show_freq_axis else None,
                    ax=ax,
                    cmap=config.cmap,
                    vmin=vmin,
                    vmax=vmax,
                    fmin=fmin,
                    fmax=fmax
                )
            else:
                img = ax.imshow(
                    data,
                    aspect=config.aspect,
                    origin=config.origin,
                    cmap=config.cmap,
                    interpolation=config.interpolation,
                    vmin=vmin,
                    vmax=vmax
                )

            # Add colorbar
            if config.show_colorbar:
                cbar = fig.colorbar(img, ax=ax, format='%+2.0f')
                if config.colorbar_label:
                    cbar.set_label(config.colorbar_label, fontsize=config.label_fontsize)

            # Set labels
            if config.show_axes:
                if config.xlabel:
                    ax.set_xlabel(config.xlabel, fontsize=config.label_fontsize)
                if config.ylabel:
                    ax.set_ylabel(config.ylabel, fontsize=config.label_fontsize)
                ax.tick_params(labelsize=config.tick_fontsize)

            # Set title
            if config.show_title and config.title:
                ax.set_title(config.title, fontsize=config.title_fontsize)

        # Apply tight layout
        if config.tight_layout:
            plt.tight_layout(pad=config.pad_inches)

        return fig

    def save(
        self,
        data: np.ndarray,
        output_path: Union[str, Path],
        sr: Optional[int] = None,
        hop_length: Optional[int] = None,
        config: Optional[ImageConfig] = None,
        y_axis: Optional[str] = None,
        x_axis: Optional[str] = 'time',
        fmin: Optional[float] = None,
        fmax: Optional[float] = None,
        close_fig: bool = True
    ) -> Path:
        """
        Save spectrogram as an image file.

        Args:
            data: 2D spectrogram array
            output_path: Path to save the image
            sr: Sample rate
            hop_length: Hop length
            config: Image configuration
            y_axis: Y-axis type
            x_axis: X-axis type
            fmin: Minimum frequency
            fmax: Maximum frequency
            close_fig: Whether to close the figure after saving

        Returns:
            Path to saved image
        """
        config = config or self.default_config
        plt = self._import_matplotlib()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Generate figure
        fig = self.generate(
            data, sr, hop_length, config, y_axis, x_axis, fmin, fmax
        )

        # Determine format from extension or config
        fmt = output_path.suffix[1:] if output_path.suffix else config.format

        # Save with appropriate options
        save_kwargs = {
            'dpi': config.dpi,
            'format': fmt,
            'facecolor': config.facecolor if not config.transparent else 'none',
            'transparent': config.transparent,
            'bbox_inches': 'tight' if config.tight_layout else None,
            'pad_inches': config.pad_inches
        }

        if fmt in ['jpeg', 'jpg']:
            save_kwargs['quality'] = config.quality

        fig.savefig(str(output_path), **save_kwargs)

        if close_fig:
            plt.close(fig)

        return output_path

    def save_raw(
        self,
        data: np.ndarray,
        output_path: Union[str, Path],
        config: Optional[ImageConfig] = None
    ) -> Path:
        """
        Save spectrogram as a raw image without any decorations.

        Args:
            data: 2D spectrogram array
            output_path: Path to save the image
            config: Image configuration

        Returns:
            Path to saved image
        """
        config = config or self.default_config
        config = ImageConfig(**{**config.__dict__, 'raw_image': True})

        return self.save(data, output_path, config=config)

    def save_numpy_image(
        self,
        data: np.ndarray,
        output_path: Union[str, Path],
        cmap: str = 'viridis',
        normalize: bool = True
    ) -> Path:
        """
        Save spectrogram directly as an image using PIL/imageio.

        This method doesn't use matplotlib and creates cleaner raw images.

        Args:
            data: 2D spectrogram array
            output_path: Path to save the image
            cmap: Colormap name
            normalize: Normalize data to [0, 1]

        Returns:
            Path to saved image
        """
        try:
            from PIL import Image
        except ImportError:
            raise ImportError("PIL is required. Install with: pip install Pillow")

        plt = self._import_matplotlib()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Normalize data
        if normalize:
            data_min, data_max = data.min(), data.max()
            if data_max > data_min:
                data = (data - data_min) / (data_max - data_min)
            else:
                data = np.zeros_like(data)

        # Get colormap
        cm = plt.get_cmap(cmap)

        # Apply colormap
        colored = cm(data)

        # Convert to uint8
        img_array = (colored[:, :, :3] * 255).astype(np.uint8)

        # Flip vertically (origin='lower')
        img_array = np.flipud(img_array)

        # Create and save image
        img = Image.fromarray(img_array)
        img.save(str(output_path))

        return output_path

    def create_mosaic(
        self,
        spectrograms: Dict[str, np.ndarray],
        output_path: Union[str, Path],
        sr: Optional[int] = None,
        hop_length: Optional[int] = None,
        config: Optional[ImageConfig] = None,
        ncols: int = 2
    ) -> Path:
        """
        Create a mosaic of multiple spectrograms.

        Args:
            spectrograms: Dictionary mapping names to spectrogram arrays
            output_path: Path to save the mosaic
            sr: Sample rate
            hop_length: Hop length
            config: Image configuration
            ncols: Number of columns in the mosaic

        Returns:
            Path to saved mosaic
        """
        config = config or self.default_config
        plt = self._import_matplotlib()
        librosa = self._import_librosa()

        n_specs = len(spectrograms)
        nrows = (n_specs + ncols - 1) // ncols

        # Create figure
        fig_width = config.width / config.dpi * ncols
        fig_height = config.height / config.dpi * nrows
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height), dpi=config.dpi)

        if nrows == 1 and ncols == 1:
            axes = [[axes]]
        elif nrows == 1:
            axes = [axes]
        elif ncols == 1:
            axes = [[ax] for ax in axes]

        # Plot each spectrogram
        for idx, (name, data) in enumerate(spectrograms.items()):
            row = idx // ncols
            col = idx % ncols
            ax = axes[row][col]

            if sr is not None and hop_length is not None:
                librosa.display.specshow(
                    data,
                    sr=sr,
                    hop_length=hop_length,
                    ax=ax,
                    cmap=config.cmap
                )
            else:
                ax.imshow(data, aspect='auto', origin='lower', cmap=config.cmap)

            ax.set_title(name, fontsize=config.title_fontsize)

        # Hide empty subplots
        for idx in range(n_specs, nrows * ncols):
            row = idx // ncols
            col = idx % ncols
            axes[row][col].axis('off')

        plt.tight_layout()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=config.dpi, bbox_inches='tight')
        plt.close(fig)

        return output_path

    @staticmethod
    def get_available_colormaps() -> List[str]:
        """Get list of available color maps."""
        return [cm.value for cm in ColorMap]

    @staticmethod
    def get_available_formats() -> List[str]:
        """Get list of available image formats."""
        return [fmt.value for fmt in ImageFormat]

    @staticmethod
    def get_interpolation_methods() -> List[str]:
        """Get list of available interpolation methods."""
        return ImageGenerator.INTERPOLATION_METHODS


class ImageBatchGenerator:
    """
    Batch generator for creating multiple images with consistent settings.

    Example:
        >>> batch_gen = ImageBatchGenerator(output_dir="output/")
        >>> batch_gen.set_config(ImageConfig(cmap='magma', width=512))
        >>> batch_gen.add(spectrogram1, "spec1.png")
        >>> batch_gen.add(spectrogram2, "spec2.png")
        >>> batch_gen.generate_all()
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        config: Optional[ImageConfig] = None
    ):
        """
        Initialize batch generator.

        Args:
            output_dir: Directory for output images
            config: Default configuration
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or ImageConfig()
        self.generator = ImageGenerator(self.config)
        self._queue: List[Dict[str, Any]] = []

    def set_config(self, config: ImageConfig):
        """Set configuration."""
        self.config = config
        self.generator = ImageGenerator(config)

    def add(
        self,
        data: np.ndarray,
        filename: str,
        sr: Optional[int] = None,
        hop_length: Optional[int] = None,
        y_axis: Optional[str] = None,
        config: Optional[ImageConfig] = None
    ):
        """Add an item to the batch queue."""
        self._queue.append({
            'data': data,
            'filename': filename,
            'sr': sr,
            'hop_length': hop_length,
            'y_axis': y_axis,
            'config': config
        })

    def generate_all(self, progress_callback=None) -> List[Path]:
        """
        Generate all queued images.

        Args:
            progress_callback: Optional callback(current, total, filename)

        Returns:
            List of generated file paths
        """
        results = []

        for i, item in enumerate(self._queue):
            output_path = self.output_dir / item['filename']
            config = item['config'] or self.config

            path = self.generator.save(
                data=item['data'],
                output_path=output_path,
                sr=item['sr'],
                hop_length=item['hop_length'],
                y_axis=item['y_axis'],
                config=config
            )
            results.append(path)

            if progress_callback:
                progress_callback(i + 1, len(self._queue), item['filename'])

        self._queue.clear()
        return results

    def clear(self):
        """Clear the queue."""
        self._queue.clear()
