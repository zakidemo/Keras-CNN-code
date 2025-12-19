#!/usr/bin/env python
"""
Audio TF Converter Setup Script
===============================

Installation:
    pip install -e .

For GUI support:
    pip install -e .[gui]

For development:
    pip install -e .[dev]
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    long_description = readme_path.read_text(encoding='utf-8')
else:
    long_description = "Audio Time-Frequency Converter"

setup(
    name="audio-tf-converter",
    version="1.0.0",
    author="Audio TF Converter Team",
    author_email="",
    description="Convert audio signals to time-frequency images",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/audio-tf-converter/audio-tf-converter",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
        "Topic :: Scientific/Engineering :: Visualization",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "librosa>=0.9.0",
        "soundfile>=0.10.0",
        "matplotlib>=3.4.0",
        "Pillow>=8.0.0",
    ],
    extras_require={
        "gui": [
            "PyQt5>=5.15.0",
        ],
        "dev": [
            "pytest>=6.0.0",
            "pytest-cov>=2.0.0",
            "black>=21.0",
            "flake8>=3.9.0",
            "mypy>=0.900",
        ],
        "full": [
            "PyQt5>=5.15.0",
            "audioread>=2.1.0",
            "pydub>=0.25.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "audio-tf-converter=audio_tf_converter.cli:main",
            "atfc=audio_tf_converter.cli:main",
        ],
        "gui_scripts": [
            "audio-tf-converter-gui=audio_tf_converter.gui.main_window:run_app",
        ],
    },
    include_package_data=True,
    keywords=[
        "audio", "spectrogram", "mel", "stft", "cqt", "mfcc",
        "time-frequency", "signal processing", "visualization"
    ],
)
