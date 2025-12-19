# Audio TF Converter

A comprehensive, modular desktop application for converting audio signals to time-frequency domain representations and saving them as images.

## Features

### Supported Transforms
- **STFT** - Short-Time Fourier Transform (Spectrogram)
- **Mel Spectrogram** - Perceptually-scaled frequency representation
- **CQT** - Constant-Q Transform (logarithmic frequency scale)
- **VQT** - Variable-Q Transform
- **Chromagram** - Pitch class representation (STFT, CQT, CENS variants)
- **MFCC** - Mel-Frequency Cepstral Coefficients (with optional deltas)
- **Spectral Contrast** - Peak-valley differences in spectrum
- **Tonnetz** - Tonal centroid features
- **Tempogram** - Tempo estimation over time

### Key Features
- **Batch Processing** - Convert entire audio databases with one click
- **Multiple Formats** - Support for WAV, MP3, FLAC, OGG, M4A, and more
- **Customizable Output** - Configure image size, colormap, DPI, format
- **User-Friendly GUI** - Modern PyQt5 desktop interface
- **Command Line Interface** - For scripting and automation
- **Presets** - Quick configurations for speech, music, and more
- **Configuration Management** - Save and load processing configurations

## Installation

### Basic Installation
```bash
pip install audio-tf-converter
```

### With GUI Support
```bash
pip install audio-tf-converter[gui]
```

### Development Installation
```bash
git clone https://github.com/audio-tf-converter/audio-tf-converter
cd audio-tf-converter
pip install -e .[dev,gui]
```

## Quick Start

### GUI Application
```bash
# Launch the graphical interface
audio-tf-converter --gui
```

### Command Line

```bash
# Convert single file to mel spectrogram
audio-tf-converter audio.wav -o spectrogram.png

# Convert with specific transform
audio-tf-converter audio.wav -o output.png --transform cqt

# Batch convert directory
audio-tf-converter input_dir/ -o output_dir/ --batch --recursive

# Custom parameters
audio-tf-converter audio.wav -o output.png \
    --transform mel \
    --n-mels 128 \
    --hop-length 512 \
    --cmap magma \
    --width 1024 \
    --height 512
```

### Python API

```python
from audio_tf_converter import SignalProcessor, TransformEngine, ImageGenerator
from audio_tf_converter.transforms import MelConfig
from audio_tf_converter.utils import ImageConfig

# Load audio
processor = SignalProcessor()
signal = processor.load("audio.wav", sr=22050, mono=True)

# Compute transform
engine = TransformEngine()
mel_config = MelConfig(n_mels=128, n_fft=2048, hop_length=512)
spectrogram = engine.mel_spectrogram(signal.data, signal.sample_rate, mel_config)

# Save as image
generator = ImageGenerator()
img_config = ImageConfig(width=800, height=600, cmap='viridis')
generator.save(spectrogram, "output.png", sr=22050, hop_length=512, config=img_config)
```

### Batch Processing

```python
from audio_tf_converter import BatchProcessor, TransformEngine
from audio_tf_converter.transforms import MelConfig
from audio_tf_converter.utils import ImageConfig, ImageGenerator

# Create batch processor
batch = BatchProcessor(
    input_dir="audio_database/",
    output_dir="spectrograms/",
    recursive=True,
    max_workers=4
)

# Define processing function
def process_file(input_path, output_path):
    processor = SignalProcessor()
    engine = TransformEngine()
    generator = ImageGenerator()

    signal = processor.load(input_path, sr=22050)
    spec = engine.mel_spectrogram(signal.data, signal.sample_rate)
    generator.save(spec, output_path, sr=22050, hop_length=512)

batch.set_transform(process_file)

# Process with progress callback
def on_progress(current, total, message):
    print(f"[{current}/{total}] {message}")

result = batch.process(progress_callback=on_progress)
print(f"Processed {result.successful}/{result.total_files} files")
```

## Configuration Options

### Transform Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_fft` | FFT window size | 2048 |
| `hop_length` | Samples between frames | 512 |
| `n_mels` | Number of mel bands | 128 |
| `n_mfcc` | Number of MFCCs | 13 |
| `fmin` | Minimum frequency (Hz) | 0 |
| `fmax` | Maximum frequency (Hz) | sr/2 |
| `window` | Window function | 'hann' |

### Image Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `width` | Image width (pixels) | 800 |
| `height` | Image height (pixels) | 600 |
| `dpi` | Dots per inch | 100 |
| `cmap` | Colormap | 'viridis' |
| `format` | Output format | 'png' |
| `show_axes` | Display axes | True |
| `show_colorbar` | Display colorbar | True |

### Available Colormaps

`viridis`, `plasma`, `inferno`, `magma`, `cividis`, `gray`, `hot`, `cool`, `jet`, `rainbow`, `Spectral`, `coolwarm`, `bone`, `copper`, `turbo`, `twilight`, `ocean`, `cubehelix`

## Presets

The application includes preset configurations for common use cases:

- **Speech** - Optimized for speech analysis (16kHz, 80 mel bands)
- **Music** - General music analysis (22050Hz, 128 mel bands)
- **Music CQT** - Music with logarithmic frequency scale
- **High Resolution** - Maximum detail (44100Hz, 4096 FFT)
- **MFCC Analysis** - Standard MFCC extraction
- **Chromagram** - Pitch class analysis

## Project Structure

```
audio_tf_converter/
├── __init__.py           # Package initialization
├── cli.py                # Command-line interface
├── core/
│   ├── signal_processor.py   # Audio loading and preprocessing
│   └── batch_processor.py    # Batch processing engine
├── transforms/
│   ├── transform_engine.py   # Transform computation
│   └── transform_configs.py  # Configuration dataclasses
├── utils/
│   ├── image_generator.py    # Image generation
│   └── config_manager.py     # Configuration management
├── gui/
│   ├── main_window.py        # Main application window
│   └── widgets.py            # Custom GUI widgets
├── requirements.txt
└── setup.py
```

## Requirements

- Python 3.8+
- numpy >= 1.20.0
- scipy >= 1.7.0
- librosa >= 0.9.0
- soundfile >= 0.10.0
- matplotlib >= 3.4.0
- Pillow >= 8.0.0
- PyQt5 >= 5.15.0 (for GUI)

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
