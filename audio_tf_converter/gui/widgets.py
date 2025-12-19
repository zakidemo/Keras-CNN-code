"""
GUI Widgets Module
==================

Custom widgets for the Audio TF Converter GUI.
"""

from typing import Optional, Dict, Any, List, Callable
import sys


def check_pyqt():
    """Check if PyQt5 is available."""
    try:
        from PyQt5.QtWidgets import QWidget
        return True
    except ImportError:
        return False


if check_pyqt():
    from PyQt5.QtWidgets import (
        QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
        QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
        QComboBox, QCheckBox, QPushButton, QGroupBox,
        QProgressBar, QTextEdit, QFileDialog, QSlider,
        QScrollArea, QFrame, QSplitter, QTabWidget,
        QListWidget, QListWidgetItem, QMessageBox
    )
    from PyQt5.QtCore import Qt, pyqtSignal, QThread, QTimer
    from PyQt5.QtGui import QPixmap, QImage, QFont


class TransformConfigWidget(QWidget):
    """Widget for configuring transform parameters."""

    config_changed = pyqtSignal(dict)

    TRANSFORM_TYPES = [
        ('STFT (Spectrogram)', 'stft'),
        ('Mel Spectrogram', 'mel'),
        ('CQT (Constant-Q)', 'cqt'),
        ('VQT (Variable-Q)', 'vqt'),
        ('Chromagram', 'chroma'),
        ('MFCC', 'mfcc'),
        ('Spectral Contrast', 'spectral_contrast'),
        ('Tonnetz', 'tonnetz'),
        ('Tempogram', 'tempogram')
    ]

    WINDOW_TYPES = [
        'hann', 'hamming', 'blackman', 'bartlett',
        'kaiser', 'gaussian', 'rectangular'
    ]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Transform type selection
        type_group = QGroupBox("Transform Type")
        type_layout = QVBoxLayout(type_group)

        self.transform_combo = QComboBox()
        for name, value in self.TRANSFORM_TYPES:
            self.transform_combo.addItem(name, value)
        self.transform_combo.currentIndexChanged.connect(self._on_transform_changed)
        type_layout.addWidget(self.transform_combo)

        layout.addWidget(type_group)

        # Common parameters
        common_group = QGroupBox("Common Parameters")
        common_layout = QGridLayout(common_group)

        # Sample Rate
        common_layout.addWidget(QLabel("Sample Rate:"), 0, 0)
        self.sr_spin = QSpinBox()
        self.sr_spin.setRange(8000, 192000)
        self.sr_spin.setValue(22050)
        self.sr_spin.setSingleStep(100)
        self.sr_spin.valueChanged.connect(self._emit_config)
        common_layout.addWidget(self.sr_spin, 0, 1)

        # n_fft
        common_layout.addWidget(QLabel("FFT Size (n_fft):"), 1, 0)
        self.nfft_combo = QComboBox()
        for n in [256, 512, 1024, 2048, 4096, 8192]:
            self.nfft_combo.addItem(str(n), n)
        self.nfft_combo.setCurrentIndex(3)  # Default 2048
        self.nfft_combo.currentIndexChanged.connect(self._emit_config)
        common_layout.addWidget(self.nfft_combo, 1, 1)

        # Hop Length
        common_layout.addWidget(QLabel("Hop Length:"), 2, 0)
        self.hop_spin = QSpinBox()
        self.hop_spin.setRange(64, 4096)
        self.hop_spin.setValue(512)
        self.hop_spin.setSingleStep(64)
        self.hop_spin.valueChanged.connect(self._emit_config)
        common_layout.addWidget(self.hop_spin, 2, 1)

        # Window Type
        common_layout.addWidget(QLabel("Window:"), 3, 0)
        self.window_combo = QComboBox()
        self.window_combo.addItems(self.WINDOW_TYPES)
        self.window_combo.currentIndexChanged.connect(self._emit_config)
        common_layout.addWidget(self.window_combo, 3, 1)

        layout.addWidget(common_group)

        # Mel-specific parameters
        self.mel_group = QGroupBox("Mel Spectrogram Parameters")
        mel_layout = QGridLayout(self.mel_group)

        mel_layout.addWidget(QLabel("Number of Mel Bands:"), 0, 0)
        self.n_mels_spin = QSpinBox()
        self.n_mels_spin.setRange(20, 512)
        self.n_mels_spin.setValue(128)
        self.n_mels_spin.valueChanged.connect(self._emit_config)
        mel_layout.addWidget(self.n_mels_spin, 0, 1)

        mel_layout.addWidget(QLabel("Min Frequency (Hz):"), 1, 0)
        self.fmin_spin = QDoubleSpinBox()
        self.fmin_spin.setRange(0, 8000)
        self.fmin_spin.setValue(0)
        self.fmin_spin.valueChanged.connect(self._emit_config)
        mel_layout.addWidget(self.fmin_spin, 1, 1)

        mel_layout.addWidget(QLabel("Max Frequency (Hz):"), 2, 0)
        self.fmax_spin = QDoubleSpinBox()
        self.fmax_spin.setRange(0, 96000)
        self.fmax_spin.setValue(0)  # 0 means sr/2
        self.fmax_spin.setSpecialValueText("Auto (sr/2)")
        self.fmax_spin.valueChanged.connect(self._emit_config)
        mel_layout.addWidget(self.fmax_spin, 2, 1)

        layout.addWidget(self.mel_group)

        # CQT-specific parameters
        self.cqt_group = QGroupBox("CQT/VQT Parameters")
        cqt_layout = QGridLayout(self.cqt_group)

        cqt_layout.addWidget(QLabel("Number of Bins:"), 0, 0)
        self.n_bins_spin = QSpinBox()
        self.n_bins_spin.setRange(12, 336)
        self.n_bins_spin.setValue(84)
        self.n_bins_spin.valueChanged.connect(self._emit_config)
        cqt_layout.addWidget(self.n_bins_spin, 0, 1)

        cqt_layout.addWidget(QLabel("Bins per Octave:"), 1, 0)
        self.bins_per_octave_spin = QSpinBox()
        self.bins_per_octave_spin.setRange(12, 48)
        self.bins_per_octave_spin.setValue(12)
        self.bins_per_octave_spin.valueChanged.connect(self._emit_config)
        cqt_layout.addWidget(self.bins_per_octave_spin, 1, 1)

        layout.addWidget(self.cqt_group)
        self.cqt_group.hide()

        # MFCC-specific parameters
        self.mfcc_group = QGroupBox("MFCC Parameters")
        mfcc_layout = QGridLayout(self.mfcc_group)

        mfcc_layout.addWidget(QLabel("Number of MFCCs:"), 0, 0)
        self.n_mfcc_spin = QSpinBox()
        self.n_mfcc_spin.setRange(1, 40)
        self.n_mfcc_spin.setValue(13)
        self.n_mfcc_spin.valueChanged.connect(self._emit_config)
        mfcc_layout.addWidget(self.n_mfcc_spin, 0, 1)

        self.delta_check = QCheckBox("Include Delta")
        self.delta_check.stateChanged.connect(self._emit_config)
        mfcc_layout.addWidget(self.delta_check, 1, 0)

        self.delta2_check = QCheckBox("Include Delta-Delta")
        self.delta2_check.stateChanged.connect(self._emit_config)
        mfcc_layout.addWidget(self.delta2_check, 1, 1)

        layout.addWidget(self.mfcc_group)
        self.mfcc_group.hide()

        # Chroma parameters
        self.chroma_group = QGroupBox("Chromagram Parameters")
        chroma_layout = QGridLayout(self.chroma_group)

        chroma_layout.addWidget(QLabel("Method:"), 0, 0)
        self.chroma_method_combo = QComboBox()
        self.chroma_method_combo.addItems(['stft', 'cqt', 'cens'])
        self.chroma_method_combo.currentIndexChanged.connect(self._emit_config)
        chroma_layout.addWidget(self.chroma_method_combo, 0, 1)

        chroma_layout.addWidget(QLabel("Number of Chroma:"), 1, 0)
        self.n_chroma_spin = QSpinBox()
        self.n_chroma_spin.setRange(12, 24)
        self.n_chroma_spin.setValue(12)
        self.n_chroma_spin.valueChanged.connect(self._emit_config)
        chroma_layout.addWidget(self.n_chroma_spin, 1, 1)

        layout.addWidget(self.chroma_group)
        self.chroma_group.hide()

        # Output options
        output_group = QGroupBox("Output Options")
        output_layout = QGridLayout(output_group)

        output_layout.addWidget(QLabel("Scale:"), 0, 0)
        self.scale_combo = QComboBox()
        self.scale_combo.addItems(['dB', 'Linear', 'Log'])
        self.scale_combo.currentIndexChanged.connect(self._emit_config)
        output_layout.addWidget(self.scale_combo, 0, 1)

        output_layout.addWidget(QLabel("Dynamic Range (dB):"), 1, 0)
        self.top_db_spin = QSpinBox()
        self.top_db_spin.setRange(20, 120)
        self.top_db_spin.setValue(80)
        self.top_db_spin.valueChanged.connect(self._emit_config)
        output_layout.addWidget(self.top_db_spin, 1, 1)

        layout.addWidget(output_group)

        layout.addStretch()

    def _on_transform_changed(self):
        """Handle transform type change."""
        transform = self.transform_combo.currentData()

        # Show/hide relevant parameter groups
        self.mel_group.setVisible(transform in ['mel', 'mfcc'])
        self.cqt_group.setVisible(transform in ['cqt', 'vqt'])
        self.mfcc_group.setVisible(transform == 'mfcc')
        self.chroma_group.setVisible(transform == 'chroma')

        self._emit_config()

    def _emit_config(self):
        """Emit current configuration."""
        config = self.get_config()
        self.config_changed.emit(config)

    def get_config(self) -> Dict[str, Any]:
        """Get current configuration as dictionary."""
        return {
            'transform_type': self.transform_combo.currentData(),
            'sample_rate': self.sr_spin.value(),
            'n_fft': self.nfft_combo.currentData(),
            'hop_length': self.hop_spin.value(),
            'window': self.window_combo.currentText(),
            'n_mels': self.n_mels_spin.value(),
            'fmin': self.fmin_spin.value(),
            'fmax': self.fmax_spin.value() if self.fmax_spin.value() > 0 else None,
            'n_bins': self.n_bins_spin.value(),
            'bins_per_octave': self.bins_per_octave_spin.value(),
            'n_mfcc': self.n_mfcc_spin.value(),
            'include_delta': self.delta_check.isChecked(),
            'include_delta2': self.delta2_check.isChecked(),
            'chroma_method': self.chroma_method_combo.currentText(),
            'n_chroma': self.n_chroma_spin.value(),
            'scale': self.scale_combo.currentText().lower(),
            'top_db': self.top_db_spin.value()
        }

    def set_config(self, config: Dict[str, Any]):
        """Set configuration from dictionary."""
        if 'transform_type' in config:
            index = self.transform_combo.findData(config['transform_type'])
            if index >= 0:
                self.transform_combo.setCurrentIndex(index)

        if 'sample_rate' in config:
            self.sr_spin.setValue(config['sample_rate'])

        if 'n_fft' in config:
            index = self.nfft_combo.findData(config['n_fft'])
            if index >= 0:
                self.nfft_combo.setCurrentIndex(index)

        if 'hop_length' in config:
            self.hop_spin.setValue(config['hop_length'])

        if 'n_mels' in config:
            self.n_mels_spin.setValue(config['n_mels'])

        if 'n_mfcc' in config:
            self.n_mfcc_spin.setValue(config['n_mfcc'])


class ImageConfigWidget(QWidget):
    """Widget for configuring image output parameters."""

    config_changed = pyqtSignal(dict)

    COLORMAPS = [
        'viridis', 'plasma', 'inferno', 'magma', 'cividis',
        'gray', 'gray_r', 'hot', 'hot_r', 'cool', 'jet',
        'rainbow', 'Spectral', 'coolwarm', 'bone', 'copper',
        'pink', 'turbo', 'twilight', 'ocean', 'cubehelix'
    ]

    IMAGE_FORMATS = ['png', 'jpg', 'jpeg', 'tiff', 'bmp', 'webp', 'svg', 'pdf']

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Dimensions
        dim_group = QGroupBox("Image Dimensions")
        dim_layout = QGridLayout(dim_group)

        dim_layout.addWidget(QLabel("Width (px):"), 0, 0)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(100, 4096)
        self.width_spin.setValue(800)
        self.width_spin.setSingleStep(50)
        self.width_spin.valueChanged.connect(self._emit_config)
        dim_layout.addWidget(self.width_spin, 0, 1)

        dim_layout.addWidget(QLabel("Height (px):"), 1, 0)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(100, 4096)
        self.height_spin.setValue(600)
        self.height_spin.setSingleStep(50)
        self.height_spin.valueChanged.connect(self._emit_config)
        dim_layout.addWidget(self.height_spin, 1, 1)

        dim_layout.addWidget(QLabel("DPI:"), 2, 0)
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(50, 600)
        self.dpi_spin.setValue(100)
        self.dpi_spin.valueChanged.connect(self._emit_config)
        dim_layout.addWidget(self.dpi_spin, 2, 1)

        layout.addWidget(dim_group)

        # Appearance
        appear_group = QGroupBox("Appearance")
        appear_layout = QGridLayout(appear_group)

        appear_layout.addWidget(QLabel("Colormap:"), 0, 0)
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(self.COLORMAPS)
        self.cmap_combo.currentIndexChanged.connect(self._emit_config)
        appear_layout.addWidget(self.cmap_combo, 0, 1)

        appear_layout.addWidget(QLabel("Interpolation:"), 1, 0)
        self.interp_combo = QComboBox()
        self.interp_combo.addItems(['nearest', 'bilinear', 'bicubic', 'lanczos'])
        self.interp_combo.currentIndexChanged.connect(self._emit_config)
        appear_layout.addWidget(self.interp_combo, 1, 1)

        layout.addWidget(appear_group)

        # Display options
        display_group = QGroupBox("Display Options")
        display_layout = QVBoxLayout(display_group)

        self.axes_check = QCheckBox("Show Axes")
        self.axes_check.setChecked(True)
        self.axes_check.stateChanged.connect(self._emit_config)
        display_layout.addWidget(self.axes_check)

        self.colorbar_check = QCheckBox("Show Colorbar")
        self.colorbar_check.setChecked(True)
        self.colorbar_check.stateChanged.connect(self._emit_config)
        display_layout.addWidget(self.colorbar_check)

        self.title_check = QCheckBox("Show Title")
        self.title_check.setChecked(True)
        self.title_check.stateChanged.connect(self._emit_config)
        display_layout.addWidget(self.title_check)

        self.raw_check = QCheckBox("Raw Image (no decorations)")
        self.raw_check.stateChanged.connect(self._on_raw_changed)
        display_layout.addWidget(self.raw_check)

        layout.addWidget(display_group)

        # Output format
        format_group = QGroupBox("Output Format")
        format_layout = QGridLayout(format_group)

        format_layout.addWidget(QLabel("Format:"), 0, 0)
        self.format_combo = QComboBox()
        self.format_combo.addItems(self.IMAGE_FORMATS)
        self.format_combo.currentIndexChanged.connect(self._emit_config)
        format_layout.addWidget(self.format_combo, 0, 1)

        format_layout.addWidget(QLabel("JPEG Quality:"), 1, 0)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(95)
        self.quality_spin.valueChanged.connect(self._emit_config)
        format_layout.addWidget(self.quality_spin, 1, 1)

        self.transparent_check = QCheckBox("Transparent Background")
        self.transparent_check.stateChanged.connect(self._emit_config)
        format_layout.addWidget(self.transparent_check, 2, 0, 1, 2)

        layout.addWidget(format_group)

        layout.addStretch()

    def _on_raw_changed(self, state):
        """Handle raw image checkbox change."""
        raw = state == Qt.Checked
        self.axes_check.setEnabled(not raw)
        self.colorbar_check.setEnabled(not raw)
        self.title_check.setEnabled(not raw)
        self._emit_config()

    def _emit_config(self):
        """Emit current configuration."""
        config = self.get_config()
        self.config_changed.emit(config)

    def get_config(self) -> Dict[str, Any]:
        """Get current configuration."""
        return {
            'width': self.width_spin.value(),
            'height': self.height_spin.value(),
            'dpi': self.dpi_spin.value(),
            'cmap': self.cmap_combo.currentText(),
            'interpolation': self.interp_combo.currentText(),
            'show_axes': self.axes_check.isChecked(),
            'show_colorbar': self.colorbar_check.isChecked(),
            'show_title': self.title_check.isChecked(),
            'raw_image': self.raw_check.isChecked(),
            'format': self.format_combo.currentText(),
            'quality': self.quality_spin.value(),
            'transparent': self.transparent_check.isChecked()
        }

    def set_config(self, config: Dict[str, Any]):
        """Set configuration from dictionary."""
        if 'width' in config:
            self.width_spin.setValue(config['width'])
        if 'height' in config:
            self.height_spin.setValue(config['height'])
        if 'dpi' in config:
            self.dpi_spin.setValue(config['dpi'])
        if 'cmap' in config:
            index = self.cmap_combo.findText(config['cmap'])
            if index >= 0:
                self.cmap_combo.setCurrentIndex(index)


class BatchProgressWidget(QWidget):
    """Widget for displaying batch processing progress."""

    cancel_requested = pyqtSignal()
    pause_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        # Status label
        self.status_label = QLabel("Ready")
        layout.addWidget(self.status_label)

        # Statistics
        stats_layout = QHBoxLayout()

        self.processed_label = QLabel("Processed: 0")
        stats_layout.addWidget(self.processed_label)

        self.success_label = QLabel("Success: 0")
        stats_layout.addWidget(self.success_label)

        self.failed_label = QLabel("Failed: 0")
        stats_layout.addWidget(self.failed_label)

        self.time_label = QLabel("Time: 0:00")
        stats_layout.addWidget(self.time_label)

        layout.addLayout(stats_layout)

        # Control buttons
        btn_layout = QHBoxLayout()

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(self._on_pause_clicked)
        self.pause_btn.setEnabled(False)
        btn_layout.addWidget(self.pause_btn)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_requested.emit)
        self.cancel_btn.setEnabled(False)
        btn_layout.addWidget(self.cancel_btn)

        layout.addLayout(btn_layout)

        # Log area
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(150)
        layout.addWidget(self.log_text)

        self._is_paused = False

    def _on_pause_clicked(self):
        """Handle pause button click."""
        self._is_paused = not self._is_paused
        self.pause_btn.setText("Resume" if self._is_paused else "Pause")
        self.pause_requested.emit()

    def start_processing(self, total: int):
        """Start processing mode."""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(0)
        self.pause_btn.setEnabled(True)
        self.cancel_btn.setEnabled(True)
        self.log_text.clear()
        self._is_paused = False
        self.pause_btn.setText("Pause")

    def update_progress(self, current: int, total: int, message: str = ""):
        """Update progress."""
        self.progress_bar.setValue(current)
        self.processed_label.setText(f"Processed: {current}/{total}")
        if message:
            self.status_label.setText(message)

    def update_stats(self, success: int, failed: int, elapsed_time: float):
        """Update statistics."""
        self.success_label.setText(f"Success: {success}")
        self.failed_label.setText(f"Failed: {failed}")

        mins = int(elapsed_time // 60)
        secs = int(elapsed_time % 60)
        self.time_label.setText(f"Time: {mins}:{secs:02d}")

    def log(self, message: str):
        """Add a log message."""
        self.log_text.append(message)

    def finish_processing(self):
        """Finish processing mode."""
        self.pause_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self.status_label.setText("Complete")

    def reset(self):
        """Reset the widget."""
        self.progress_bar.setValue(0)
        self.status_label.setText("Ready")
        self.processed_label.setText("Processed: 0")
        self.success_label.setText("Success: 0")
        self.failed_label.setText("Failed: 0")
        self.time_label.setText("Time: 0:00")
        self.log_text.clear()
        self.pause_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)


class PreviewWidget(QWidget):
    """Widget for previewing spectrograms."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # Image display
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(400, 300)
        self.image_label.setStyleSheet("background-color: #2d2d2d; border: 1px solid #555;")

        scroll = QScrollArea()
        scroll.setWidget(self.image_label)
        scroll.setWidgetResizable(True)
        layout.addWidget(scroll)

        # Info label
        self.info_label = QLabel("No preview")
        self.info_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.info_label)

        # Zoom controls
        zoom_layout = QHBoxLayout()

        zoom_layout.addWidget(QLabel("Zoom:"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(25, 400)
        self.zoom_slider.setValue(100)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        zoom_layout.addWidget(self.zoom_slider)

        self.zoom_label = QLabel("100%")
        zoom_layout.addWidget(self.zoom_label)

        layout.addLayout(zoom_layout)

        self._current_pixmap = None

    def set_image(self, image_path: str):
        """Set image from file path."""
        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            self._current_pixmap = pixmap
            self._apply_zoom()
            self.info_label.setText(f"Size: {pixmap.width()} x {pixmap.height()}")
        else:
            self.info_label.setText("Failed to load image")

    def set_image_data(self, data, width: int, height: int):
        """Set image from raw data."""
        try:
            image = QImage(data, width, height, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(image)
            self._current_pixmap = pixmap
            self._apply_zoom()
            self.info_label.setText(f"Size: {width} x {height}")
        except Exception as e:
            self.info_label.setText(f"Error: {str(e)}")

    def _on_zoom_changed(self, value):
        """Handle zoom change."""
        self.zoom_label.setText(f"{value}%")
        self._apply_zoom()

    def _apply_zoom(self):
        """Apply current zoom to image."""
        if self._current_pixmap:
            zoom = self.zoom_slider.value() / 100.0
            scaled = self._current_pixmap.scaled(
                int(self._current_pixmap.width() * zoom),
                int(self._current_pixmap.height() * zoom),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.image_label.setPixmap(scaled)

    def clear(self):
        """Clear the preview."""
        self.image_label.clear()
        self._current_pixmap = None
        self.info_label.setText("No preview")


class FileListWidget(QWidget):
    """Widget for managing a list of files."""

    files_changed = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        # File list
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QListWidget.ExtendedSelection)
        layout.addWidget(self.file_list)

        # Buttons
        btn_layout = QHBoxLayout()

        self.add_btn = QPushButton("Add Files")
        self.add_btn.clicked.connect(self._on_add_files)
        btn_layout.addWidget(self.add_btn)

        self.add_folder_btn = QPushButton("Add Folder")
        self.add_folder_btn.clicked.connect(self._on_add_folder)
        btn_layout.addWidget(self.add_folder_btn)

        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self._on_remove)
        btn_layout.addWidget(self.remove_btn)

        self.clear_btn = QPushButton("Clear All")
        self.clear_btn.clicked.connect(self._on_clear)
        btn_layout.addWidget(self.clear_btn)

        layout.addLayout(btn_layout)

        # Count label
        self.count_label = QLabel("0 files")
        layout.addWidget(self.count_label)

    def _on_add_files(self):
        """Add files from dialog."""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Audio Files",
            "",
            "Audio Files (*.wav *.mp3 *.flac *.ogg *.m4a);;All Files (*.*)"
        )
        if files:
            for f in files:
                self.file_list.addItem(f)
            self._update_count()
            self.files_changed.emit(self.get_files())

    def _on_add_folder(self):
        """Add folder from dialog."""
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            from pathlib import Path
            for ext in ['*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a']:
                for f in Path(folder).rglob(ext):
                    self.file_list.addItem(str(f))
            self._update_count()
            self.files_changed.emit(self.get_files())

    def _on_remove(self):
        """Remove selected files."""
        for item in self.file_list.selectedItems():
            self.file_list.takeItem(self.file_list.row(item))
        self._update_count()
        self.files_changed.emit(self.get_files())

    def _on_clear(self):
        """Clear all files."""
        self.file_list.clear()
        self._update_count()
        self.files_changed.emit([])

    def _update_count(self):
        """Update file count label."""
        count = self.file_list.count()
        self.count_label.setText(f"{count} file{'s' if count != 1 else ''}")

    def get_files(self) -> List[str]:
        """Get list of files."""
        return [self.file_list.item(i).text() for i in range(self.file_list.count())]

    def set_files(self, files: List[str]):
        """Set file list."""
        self.file_list.clear()
        for f in files:
            self.file_list.addItem(f)
        self._update_count()
