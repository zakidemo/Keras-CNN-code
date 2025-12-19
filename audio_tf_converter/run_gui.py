#!/usr/bin/env python
"""
Quick launcher for Audio TF Converter GUI.

Usage:
    python run_gui.py
"""

import sys


def main():
    """Launch the GUI application."""
    try:
        from gui.main_window import run_app
        return run_app()
    except ImportError as e:
        print("=" * 60)
        print("Audio TF Converter - GUI Launcher")
        print("=" * 60)
        print()
        print("Error: Required dependencies not installed.")
        print()
        print("Please install the required packages:")
        print("    pip install PyQt5 librosa matplotlib numpy scipy soundfile Pillow")
        print()
        print(f"Details: {e}")
        print()
        return 1


if __name__ == '__main__':
    sys.exit(main())
