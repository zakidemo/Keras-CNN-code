#!/usr/bin/env python
"""
Command Line Interface for Audio TF Converter
==============================================

Usage:
    audio-tf-converter input.wav -o output.png
    audio-tf-converter input_dir/ -o output_dir/ --batch
    audio-tf-converter --gui
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, List


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        prog='audio-tf-converter',
        description='Convert audio signals to time-frequency images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Convert single file to mel spectrogram
  audio-tf-converter audio.wav -o spectrogram.png

  # Convert with specific transform
  audio-tf-converter audio.wav -o output.png --transform cqt

  # Batch convert entire directory
  audio-tf-converter input_dir/ -o output_dir/ --batch

  # Launch GUI
  audio-tf-converter --gui

  # Custom parameters
  audio-tf-converter audio.wav -o output.png --n-mels 128 --hop-length 512

Available transforms:
  stft    - Short-Time Fourier Transform
  mel     - Mel Spectrogram (default)
  cqt     - Constant-Q Transform
  vqt     - Variable-Q Transform
  chroma  - Chromagram
  mfcc    - Mel-Frequency Cepstral Coefficients
'''
    )

    # Input/Output
    parser.add_argument(
        'input',
        nargs='?',
        help='Input audio file or directory'
    )

    parser.add_argument(
        '-o', '--output',
        help='Output image file or directory'
    )

    # Mode
    parser.add_argument(
        '--gui',
        action='store_true',
        help='Launch graphical interface'
    )

    parser.add_argument(
        '--batch',
        action='store_true',
        help='Batch process directory'
    )

    # Transform settings
    transform_group = parser.add_argument_group('Transform Options')

    transform_group.add_argument(
        '-t', '--transform',
        choices=['stft', 'mel', 'cqt', 'vqt', 'chroma', 'mfcc', 'spectral_contrast', 'tonnetz', 'tempogram'],
        default='mel',
        help='Transform type (default: mel)'
    )

    transform_group.add_argument(
        '--sr', '--sample-rate',
        type=int,
        default=22050,
        dest='sample_rate',
        help='Target sample rate (default: 22050)'
    )

    transform_group.add_argument(
        '--n-fft',
        type=int,
        default=2048,
        help='FFT window size (default: 2048)'
    )

    transform_group.add_argument(
        '--hop-length',
        type=int,
        default=512,
        help='Hop length between frames (default: 512)'
    )

    transform_group.add_argument(
        '--n-mels',
        type=int,
        default=128,
        help='Number of mel bands (default: 128)'
    )

    transform_group.add_argument(
        '--n-mfcc',
        type=int,
        default=13,
        help='Number of MFCCs (default: 13)'
    )

    transform_group.add_argument(
        '--n-bins',
        type=int,
        default=84,
        help='Number of CQT/VQT bins (default: 84)'
    )

    transform_group.add_argument(
        '--fmin',
        type=float,
        default=0.0,
        help='Minimum frequency (default: 0)'
    )

    transform_group.add_argument(
        '--fmax',
        type=float,
        default=None,
        help='Maximum frequency (default: sr/2)'
    )

    # Image settings
    image_group = parser.add_argument_group('Image Options')

    image_group.add_argument(
        '--width',
        type=int,
        default=800,
        help='Image width in pixels (default: 800)'
    )

    image_group.add_argument(
        '--height',
        type=int,
        default=600,
        help='Image height in pixels (default: 600)'
    )

    image_group.add_argument(
        '--dpi',
        type=int,
        default=100,
        help='Image DPI (default: 100)'
    )

    image_group.add_argument(
        '--cmap', '--colormap',
        default='viridis',
        help='Colormap (default: viridis)'
    )

    image_group.add_argument(
        '--format',
        choices=['png', 'jpg', 'jpeg', 'tiff', 'bmp', 'webp', 'svg', 'pdf'],
        default='png',
        help='Output format (default: png)'
    )

    image_group.add_argument(
        '--no-axes',
        action='store_true',
        help='Remove axes from image'
    )

    image_group.add_argument(
        '--no-colorbar',
        action='store_true',
        help='Remove colorbar from image'
    )

    image_group.add_argument(
        '--raw',
        action='store_true',
        help='Save raw image without decorations'
    )

    # Batch settings
    batch_group = parser.add_argument_group('Batch Options')

    batch_group.add_argument(
        '--recursive', '-r',
        action='store_true',
        help='Process subdirectories recursively'
    )

    batch_group.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of parallel workers (default: 4)'
    )

    batch_group.add_argument(
        '--pattern',
        action='append',
        help='File patterns to match (can specify multiple)'
    )

    # Other
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Verbose output'
    )

    parser.add_argument(
        '--version',
        action='version',
        version='%(prog)s 1.0.0'
    )

    return parser


def process_single(
    input_path: str,
    output_path: str,
    args: argparse.Namespace
) -> bool:
    """Process a single file."""
    from .core.signal_processor import SignalProcessor
    from .transforms.transform_engine import TransformEngine
    from .transforms.transform_configs import MelConfig, STFTConfig, CQTConfig, MFCCConfig, ChromaConfig
    from .utils.image_generator import ImageGenerator, ImageConfig

    try:
        # Load audio
        processor = SignalProcessor()
        signal = processor.load(input_path, sr=args.sample_rate, mono=True)

        if args.verbose:
            print(f"Loaded: {input_path} ({signal.duration:.2f}s, {signal.sample_rate}Hz)")

        # Create transform config
        transform_engine = TransformEngine()

        if args.transform == 'mel':
            config = MelConfig(
                n_fft=args.n_fft,
                hop_length=args.hop_length,
                n_mels=args.n_mels,
                fmin=args.fmin,
                fmax=args.fmax
            )
        elif args.transform == 'stft':
            config = STFTConfig(
                n_fft=args.n_fft,
                hop_length=args.hop_length,
                fmin=args.fmin,
                fmax=args.fmax
            )
        elif args.transform in ['cqt', 'vqt']:
            config = CQTConfig(
                hop_length=args.hop_length,
                n_bins=args.n_bins,
                fmin=args.fmin if args.fmin > 0 else None
            )
        elif args.transform == 'mfcc':
            config = MFCCConfig(
                n_mfcc=args.n_mfcc,
                n_fft=args.n_fft,
                hop_length=args.hop_length,
                n_mels=args.n_mels
            )
        elif args.transform == 'chroma':
            config = ChromaConfig(
                hop_length=args.hop_length,
                n_fft=args.n_fft
            )
        else:
            config = None

        # Compute transform
        spec = transform_engine.compute(
            signal.data,
            signal.sample_rate,
            args.transform,
            config
        )

        if args.verbose:
            print(f"Transform: {args.transform}, shape: {spec.shape}")

        # Create image config
        img_config = ImageConfig(
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            cmap=args.cmap,
            format=args.format,
            show_axes=not args.no_axes,
            show_colorbar=not args.no_colorbar,
            raw_image=args.raw
        )

        # Determine y-axis type
        y_axis_map = {
            'stft': 'linear',
            'mel': 'mel',
            'cqt': 'cqt_hz',
            'vqt': 'cqt_hz',
            'chroma': 'chroma',
            'mfcc': None,
            'spectral_contrast': None,
            'tonnetz': 'tonnetz',
            'tempogram': 'tempo'
        }

        # Save image
        generator = ImageGenerator()
        generator.save(
            spec,
            output_path,
            sr=signal.sample_rate,
            hop_length=args.hop_length,
            config=img_config,
            y_axis=y_axis_map.get(args.transform)
        )

        if args.verbose:
            print(f"Saved: {output_path}")

        return True

    except Exception as e:
        print(f"Error processing {input_path}: {e}", file=sys.stderr)
        return False


def process_batch(args: argparse.Namespace) -> int:
    """Process batch of files."""
    from .core.batch_processor import BatchProcessor

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)

    # Scan files
    patterns = args.pattern or ['*.wav', '*.mp3', '*.flac', '*.ogg']
    files = []
    for pattern in patterns:
        if args.recursive:
            files.extend(input_dir.rglob(pattern))
        else:
            files.extend(input_dir.glob(pattern))

    files = sorted(set(files))

    if not files:
        print("No audio files found")
        return 0

    print(f"Found {len(files)} audio files")

    success = 0
    failed = 0

    for i, file_path in enumerate(files):
        # Determine output path
        rel_path = file_path.relative_to(input_dir)
        output_path = output_dir / rel_path.with_suffix(f'.{args.format}')
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"[{i+1}/{len(files)}] {file_path.name}")

        if process_single(str(file_path), str(output_path), args):
            success += 1
        else:
            failed += 1

    print(f"\nComplete: {success} successful, {failed} failed")
    return 0 if failed == 0 else 1


def launch_gui():
    """Launch GUI application."""
    try:
        from .gui.main_window import run_app
        return run_app()
    except ImportError as e:
        print(f"Error: GUI dependencies not installed. Install with: pip install audio-tf-converter[gui]")
        print(f"Details: {e}")
        return 1


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args(argv)

    # Launch GUI if requested
    if args.gui:
        return launch_gui()

    # Check for required arguments
    if not args.input:
        parser.print_help()
        return 0

    if not args.output:
        print("Error: Output path required (-o)", file=sys.stderr)
        return 1

    # Batch or single file
    if args.batch or Path(args.input).is_dir():
        return process_batch(args)
    else:
        success = process_single(args.input, args.output, args)
        return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
