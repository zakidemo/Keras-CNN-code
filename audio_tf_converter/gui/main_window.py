"""
Main Window Module
==================

Main application window for Audio TF Converter.
"""

import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any
import tempfile
import threading
import time


def check_pyqt():
    """Check if PyQt5 is available."""
    try:
        from PyQt5.QtWidgets import QMainWindow
        return True
    except ImportError:
        return False


if check_pyqt():
    from PyQt5.QtWidgets import (
        QMainWindow, QApplication, QWidget, QVBoxLayout, QHBoxLayout,
        QSplitter, QTabWidget, QGroupBox, QPushButton, QLabel,
        QFileDialog, QMessageBox, QStatusBar, QMenuBar, QMenu,
        QAction, QToolBar, QComboBox, QLineEdit, QProgressDialog,
        QDialog, QDialogButtonBox, QTextEdit
    )
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
    from PyQt5.QtGui import QIcon, QFont

    from .widgets import (
        TransformConfigWidget,
        ImageConfigWidget,
        BatchProgressWidget,
        PreviewWidget,
        FileListWidget
    )


class ProcessingThread(QThread):
    """Thread for batch processing."""

    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str, str)

    def __init__(
        self,
        processor,
        files,
        output_dir,
        transform_config,
        image_config
    ):
        super().__init__()
        self.processor = processor
        self.files = files
        self.output_dir = output_dir
        self.transform_config = transform_config
        self.image_config = image_config
        self._stop = False

    def run(self):
        """Run the processing."""
        try:
            from ..core.signal_processor import SignalProcessor
            from ..transforms.transform_engine import TransformEngine
            from ..utils.image_generator import ImageGenerator, ImageConfig

            signal_proc = SignalProcessor()
            transform_engine = TransformEngine()
            image_gen = ImageGenerator()

            # Create image config
            img_config = ImageConfig(
                width=self.image_config.get('width', 800),
                height=self.image_config.get('height', 600),
                dpi=self.image_config.get('dpi', 100),
                cmap=self.image_config.get('cmap', 'viridis'),
                show_axes=self.image_config.get('show_axes', True),
                show_colorbar=self.image_config.get('show_colorbar', True),
                raw_image=self.image_config.get('raw_image', False),
                format=self.image_config.get('format', 'png')
            )

            total = len(self.files)
            success = 0
            failed = 0

            for i, file_path in enumerate(self.files):
                if self._stop:
                    break

                try:
                    # Load audio
                    signal = signal_proc.load(
                        file_path,
                        sr=self.transform_config.get('sample_rate', 22050),
                        mono=True
                    )

                    # Compute transform
                    transform_type = self.transform_config.get('transform_type', 'mel')
                    spec = transform_engine.compute(
                        signal.data,
                        signal.sample_rate,
                        transform_type
                    )

                    # Determine y_axis type based on transform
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
                    y_axis = y_axis_map.get(transform_type, None)

                    # Generate output path
                    input_name = Path(file_path).stem
                    output_path = Path(self.output_dir) / f"{input_name}.{img_config.format}"

                    # Save image
                    image_gen.save(
                        spec,
                        output_path,
                        sr=signal.sample_rate,
                        hop_length=self.transform_config.get('hop_length', 512),
                        config=img_config,
                        y_axis=y_axis
                    )

                    success += 1
                    self.progress.emit(i + 1, total, f"Processed: {Path(file_path).name}")

                except Exception as e:
                    failed += 1
                    self.error.emit(file_path, str(e))
                    self.progress.emit(i + 1, total, f"Failed: {Path(file_path).name}")

            self.finished.emit({
                'total': total,
                'success': success,
                'failed': failed
            })

        except Exception as e:
            self.error.emit("Processing", str(e))

    def stop(self):
        """Stop processing."""
        self._stop = True


class AboutDialog(QDialog):
    """About dialog."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About Audio TF Converter")
        self.setFixedSize(400, 300)

        layout = QVBoxLayout(self)

        title = QLabel("Audio TF Converter")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        version = QLabel("Version 1.0.0")
        version.setAlignment(Qt.AlignCenter)
        layout.addWidget(version)

        desc = QLabel(
            "A comprehensive tool for converting audio signals\n"
            "to time-frequency representations.\n\n"
            "Supports: STFT, Mel, CQT, VQT, Chromagram,\n"
            "MFCC, Spectral Contrast, Tonnetz, Tempogram"
        )
        desc.setAlignment(Qt.AlignCenter)
        layout.addWidget(desc)

        layout.addStretch()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Audio TF Converter - Time-Frequency Analysis Tool")
        self.setMinimumSize(1200, 800)

        self._processing_thread: Optional[ProcessingThread] = None
        self._start_time = 0
        self._timer = QTimer()
        self._timer.timeout.connect(self._update_timer)

        self._init_ui()
        self._create_menus()
        self._create_toolbar()
        self._create_statusbar()

    def _init_ui(self):
        """Initialize the user interface."""
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)

        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Horizontal)

        # Left panel - Configuration
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        # Tab widget for configuration
        config_tabs = QTabWidget()

        # Transform config tab
        self.transform_widget = TransformConfigWidget()
        self.transform_widget.config_changed.connect(self._on_config_changed)
        config_tabs.addTab(self.transform_widget, "Transform")

        # Image config tab
        self.image_widget = ImageConfigWidget()
        self.image_widget.config_changed.connect(self._on_config_changed)
        config_tabs.addTab(self.image_widget, "Image")

        left_layout.addWidget(config_tabs)

        # Presets
        preset_group = QGroupBox("Presets")
        preset_layout = QHBoxLayout(preset_group)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems([
            "Custom", "Speech", "Music", "Music (CQT)",
            "High Resolution", "MFCC Analysis", "Chromagram"
        ])
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        preset_layout.addWidget(self.preset_combo)

        save_preset_btn = QPushButton("Save")
        save_preset_btn.clicked.connect(self._save_preset)
        preset_layout.addWidget(save_preset_btn)

        left_layout.addWidget(preset_group)

        splitter.addWidget(left_panel)

        # Center panel - Files and Preview
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)

        # File list
        file_group = QGroupBox("Input Files")
        file_layout = QVBoxLayout(file_group)
        self.file_list_widget = FileListWidget()
        self.file_list_widget.files_changed.connect(self._on_files_changed)
        file_layout.addWidget(self.file_list_widget)
        center_layout.addWidget(file_group)

        # Output directory
        output_group = QGroupBox("Output Directory")
        output_layout = QHBoxLayout(output_group)

        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Select output directory...")
        output_layout.addWidget(self.output_edit)

        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self._browse_output)
        output_layout.addWidget(browse_btn)

        center_layout.addWidget(output_group)

        # Process buttons
        btn_layout = QHBoxLayout()

        self.preview_btn = QPushButton("Preview")
        self.preview_btn.clicked.connect(self._preview_single)
        self.preview_btn.setEnabled(False)
        btn_layout.addWidget(self.preview_btn)

        self.process_btn = QPushButton("Process All")
        self.process_btn.clicked.connect(self._process_all)
        self.process_btn.setEnabled(False)
        self.process_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        btn_layout.addWidget(self.process_btn)

        center_layout.addLayout(btn_layout)

        # Progress widget
        self.progress_widget = BatchProgressWidget()
        self.progress_widget.cancel_requested.connect(self._cancel_processing)
        self.progress_widget.pause_requested.connect(self._pause_processing)
        center_layout.addWidget(self.progress_widget)

        splitter.addWidget(center_panel)

        # Right panel - Preview
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        self.preview_widget = PreviewWidget()
        preview_layout.addWidget(self.preview_widget)
        right_layout.addWidget(preview_group)

        splitter.addWidget(right_panel)

        # Set splitter sizes
        splitter.setSizes([300, 500, 400])

        main_layout.addWidget(splitter)

    def _create_menus(self):
        """Create menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("File")

        open_action = QAction("Open Files...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_files)
        file_menu.addAction(open_action)

        open_folder_action = QAction("Open Folder...", self)
        open_folder_action.setShortcut("Ctrl+Shift+O")
        open_folder_action.triggered.connect(self._open_folder)
        file_menu.addAction(open_folder_action)

        file_menu.addSeparator()

        save_config_action = QAction("Save Configuration...", self)
        save_config_action.setShortcut("Ctrl+S")
        save_config_action.triggered.connect(self._save_config)
        file_menu.addAction(save_config_action)

        load_config_action = QAction("Load Configuration...", self)
        load_config_action.setShortcut("Ctrl+L")
        load_config_action.triggered.connect(self._load_config)
        file_menu.addAction(load_config_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Edit menu
        edit_menu = menubar.addMenu("Edit")

        clear_action = QAction("Clear All Files", self)
        clear_action.triggered.connect(lambda: self.file_list_widget._on_clear())
        edit_menu.addAction(clear_action)

        # Process menu
        process_menu = menubar.addMenu("Process")

        preview_action = QAction("Preview Selected", self)
        preview_action.setShortcut("Ctrl+P")
        preview_action.triggered.connect(self._preview_single)
        process_menu.addAction(preview_action)

        process_action = QAction("Process All", self)
        process_action.setShortcut("Ctrl+R")
        process_action.triggered.connect(self._process_all)
        process_menu.addAction(process_action)

        # Help menu
        help_menu = menubar.addMenu("Help")

        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _create_toolbar(self):
        """Create toolbar."""
        toolbar = QToolBar()
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addAction("Open", self._open_files)
        toolbar.addAction("Folder", self._open_folder)
        toolbar.addSeparator()
        toolbar.addAction("Preview", self._preview_single)
        toolbar.addAction("Process", self._process_all)

    def _create_statusbar(self):
        """Create status bar."""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready")

    def _on_config_changed(self, config: Dict[str, Any]):
        """Handle configuration change."""
        self.preset_combo.setCurrentIndex(0)  # Set to "Custom"
        self._update_buttons()

    def _on_files_changed(self, files):
        """Handle file list change."""
        self._update_buttons()

    def _update_buttons(self):
        """Update button states."""
        has_files = len(self.file_list_widget.get_files()) > 0
        has_output = bool(self.output_edit.text())

        self.preview_btn.setEnabled(has_files)
        self.process_btn.setEnabled(has_files and has_output)

    def _browse_output(self):
        """Browse for output directory."""
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if folder:
            self.output_edit.setText(folder)
            self._update_buttons()

    def _open_files(self):
        """Open file dialog."""
        self.file_list_widget._on_add_files()

    def _open_folder(self):
        """Open folder dialog."""
        self.file_list_widget._on_add_folder()

    def _on_preset_changed(self, index):
        """Handle preset selection."""
        if index == 0:  # Custom
            return

        from ..utils.config_manager import ConfigManager

        preset_map = {
            1: 'speech',
            2: 'music',
            3: 'music_cqt',
            4: 'high_resolution',
            5: 'mfcc_analysis',
            6: 'chromagram'
        }

        if index in preset_map:
            try:
                config_mgr = ConfigManager()
                preset = config_mgr.get_preset(preset_map[index])

                # Apply to widgets
                self.transform_widget.set_config({
                    'transform_type': preset.transform_type,
                    'sample_rate': preset.sample_rate,
                    'n_fft': preset.n_fft,
                    'hop_length': preset.hop_length,
                    'n_mels': preset.n_mels,
                    'n_mfcc': preset.n_mfcc
                })

                self.image_widget.set_config({
                    'width': preset.image_width,
                    'height': preset.image_height,
                    'dpi': preset.image_dpi,
                    'cmap': preset.colormap
                })

                self.statusbar.showMessage(f"Loaded preset: {preset_map[index]}")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to load preset: {e}")

    def _save_preset(self):
        """Save current settings as preset."""
        from PyQt5.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "Save Preset", "Preset name:")
        if ok and name:
            try:
                from ..utils.config_manager import ConfigManager, ProjectConfig

                config = ProjectConfig(
                    transform_type=self.transform_widget.get_config()['transform_type'],
                    sample_rate=self.transform_widget.get_config()['sample_rate'],
                    n_fft=self.transform_widget.get_config()['n_fft'],
                    hop_length=self.transform_widget.get_config()['hop_length'],
                    n_mels=self.transform_widget.get_config()['n_mels'],
                    image_width=self.image_widget.get_config()['width'],
                    image_height=self.image_widget.get_config()['height'],
                    image_dpi=self.image_widget.get_config()['dpi'],
                    colormap=self.image_widget.get_config()['cmap']
                )

                config_mgr = ConfigManager()
                config_mgr.save_preset(name, config)

                QMessageBox.information(self, "Success", f"Preset '{name}' saved!")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to save preset: {e}")

    def _save_config(self):
        """Save configuration to file."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Configuration", "", "JSON Files (*.json)"
        )
        if path:
            try:
                from ..utils.config_manager import ConfigManager, ProjectConfig

                config = ProjectConfig(
                    input_dir="",
                    output_dir=self.output_edit.text(),
                    transform_type=self.transform_widget.get_config()['transform_type'],
                    sample_rate=self.transform_widget.get_config()['sample_rate'],
                    n_fft=self.transform_widget.get_config()['n_fft'],
                    hop_length=self.transform_widget.get_config()['hop_length'],
                    n_mels=self.transform_widget.get_config()['n_mels'],
                    image_width=self.image_widget.get_config()['width'],
                    image_height=self.image_widget.get_config()['height'],
                    image_dpi=self.image_widget.get_config()['dpi'],
                    colormap=self.image_widget.get_config()['cmap']
                )

                config_mgr = ConfigManager()
                config_mgr.save(config, path)

                self.statusbar.showMessage(f"Configuration saved to {path}")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to save: {e}")

    def _load_config(self):
        """Load configuration from file."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Configuration", "", "JSON Files (*.json)"
        )
        if path:
            try:
                from ..utils.config_manager import ConfigManager

                config_mgr = ConfigManager()
                config = config_mgr.load(path)

                # Apply configuration
                self.transform_widget.set_config({
                    'transform_type': config.transform_type,
                    'sample_rate': config.sample_rate,
                    'n_fft': config.n_fft,
                    'hop_length': config.hop_length,
                    'n_mels': config.n_mels
                })

                self.image_widget.set_config({
                    'width': config.image_width,
                    'height': config.image_height,
                    'dpi': config.image_dpi,
                    'cmap': config.colormap
                })

                if config.output_dir:
                    self.output_edit.setText(config.output_dir)

                self.statusbar.showMessage(f"Configuration loaded from {path}")
            except Exception as e:
                QMessageBox.warning(self, "Error", f"Failed to load: {e}")

    def _preview_single(self):
        """Preview a single file."""
        files = self.file_list_widget.get_files()
        if not files:
            return

        file_path = files[0]

        try:
            from ..core.signal_processor import SignalProcessor
            from ..transforms.transform_engine import TransformEngine
            from ..utils.image_generator import ImageGenerator, ImageConfig

            self.statusbar.showMessage(f"Generating preview for {Path(file_path).name}...")
            QApplication.processEvents()

            # Get configs
            transform_config = self.transform_widget.get_config()
            image_config = self.image_widget.get_config()

            # Process
            signal_proc = SignalProcessor()
            transform_engine = TransformEngine()
            image_gen = ImageGenerator()

            signal = signal_proc.load(
                file_path,
                sr=transform_config.get('sample_rate', 22050),
                mono=True
            )

            spec = transform_engine.compute(
                signal.data,
                signal.sample_rate,
                transform_config['transform_type']
            )

            # Save to temp file
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                temp_path = f.name

            img_config = ImageConfig(
                width=image_config['width'],
                height=image_config['height'],
                dpi=image_config['dpi'],
                cmap=image_config['cmap'],
                show_axes=image_config['show_axes'],
                show_colorbar=image_config['show_colorbar'],
                raw_image=image_config['raw_image']
            )

            y_axis_map = {
                'stft': 'linear',
                'mel': 'mel',
                'cqt': 'cqt_hz',
                'vqt': 'cqt_hz',
                'chroma': 'chroma',
                'mfcc': None
            }

            image_gen.save(
                spec,
                temp_path,
                sr=signal.sample_rate,
                hop_length=transform_config['hop_length'],
                config=img_config,
                y_axis=y_axis_map.get(transform_config['transform_type'])
            )

            # Show preview
            self.preview_widget.set_image(temp_path)

            # Clean up temp file
            try:
                os.unlink(temp_path)
            except Exception:
                pass

            self.statusbar.showMessage("Preview generated")

        except Exception as e:
            QMessageBox.warning(self, "Error", f"Preview failed: {e}")
            self.statusbar.showMessage("Preview failed")

    def _process_all(self):
        """Process all files."""
        files = self.file_list_widget.get_files()
        output_dir = self.output_edit.text()

        if not files:
            QMessageBox.warning(self, "Warning", "No files to process")
            return

        if not output_dir:
            QMessageBox.warning(self, "Warning", "Please select an output directory")
            return

        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Get configs
        transform_config = self.transform_widget.get_config()
        image_config = self.image_widget.get_config()

        # Start processing thread
        self._processing_thread = ProcessingThread(
            None,  # Will be created in thread
            files,
            output_dir,
            transform_config,
            image_config
        )

        self._processing_thread.progress.connect(self._on_progress)
        self._processing_thread.finished.connect(self._on_finished)
        self._processing_thread.error.connect(self._on_error)

        # Update UI
        self.progress_widget.start_processing(len(files))
        self.process_btn.setEnabled(False)
        self.preview_btn.setEnabled(False)

        # Start timer
        self._start_time = time.time()
        self._timer.start(1000)

        # Start processing
        self._processing_thread.start()
        self.statusbar.showMessage("Processing...")

    def _on_progress(self, current, total, message):
        """Handle progress update."""
        self.progress_widget.update_progress(current, total, message)

    def _on_finished(self, result):
        """Handle processing finished."""
        self._timer.stop()
        elapsed = time.time() - self._start_time

        self.progress_widget.update_stats(
            result['success'],
            result['failed'],
            elapsed
        )
        self.progress_widget.finish_processing()

        self.process_btn.setEnabled(True)
        self.preview_btn.setEnabled(True)

        QMessageBox.information(
            self,
            "Complete",
            f"Processing complete!\n\n"
            f"Total: {result['total']}\n"
            f"Success: {result['success']}\n"
            f"Failed: {result['failed']}\n"
            f"Time: {int(elapsed)}s"
        )

        self.statusbar.showMessage(
            f"Complete - {result['success']}/{result['total']} successful"
        )

    def _on_error(self, file_path, error):
        """Handle processing error."""
        self.progress_widget.log(f"Error: {file_path}: {error}")

    def _cancel_processing(self):
        """Cancel processing."""
        if self._processing_thread:
            self._processing_thread.stop()
            self.statusbar.showMessage("Cancelled")

    def _pause_processing(self):
        """Pause/resume processing."""
        # Note: This would need to be implemented in the processing thread
        pass

    def _update_timer(self):
        """Update elapsed time display."""
        elapsed = time.time() - self._start_time
        self.progress_widget.update_stats(0, 0, elapsed)

    def _show_about(self):
        """Show about dialog."""
        dialog = AboutDialog(self)
        dialog.exec_()

    def closeEvent(self, event):
        """Handle window close."""
        if self._processing_thread and self._processing_thread.isRunning():
            reply = QMessageBox.question(
                self,
                "Confirm Exit",
                "Processing is still running. Are you sure you want to exit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.No:
                event.ignore()
                return

            self._processing_thread.stop()
            self._processing_thread.wait()

        event.accept()


def run_app():
    """Run the application."""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Set dark palette
    from PyQt5.QtGui import QPalette, QColor

    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, Qt.white)
    palette.setColor(QPalette.Base, QColor(25, 25, 25))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, Qt.white)
    palette.setColor(QPalette.ToolTipText, Qt.white)
    palette.setColor(QPalette.Text, Qt.white)
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, Qt.white)
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, Qt.black)

    app.setPalette(palette)

    window = MainWindow()
    window.show()

    return app.exec_()


if __name__ == '__main__':
    run_app()
