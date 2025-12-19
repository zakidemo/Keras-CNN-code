"""
Batch Processor Module
======================

Handles batch processing of audio files for bulk conversion.
"""

import os
from pathlib import Path
from typing import List, Optional, Callable, Dict, Any, Union
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import threading
import queue
import time


@dataclass
class BatchJob:
    """Represents a single batch processing job."""
    input_path: Path
    output_path: Path
    status: str = 'pending'  # pending, processing, completed, failed
    error: Optional[str] = None
    processing_time: float = 0.0


@dataclass
class BatchResult:
    """Results from batch processing."""
    total_files: int = 0
    successful: int = 0
    failed: int = 0
    skipped: int = 0
    total_time: float = 0.0
    jobs: List[BatchJob] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)


class BatchProcessor:
    """
    Batch processor for converting multiple audio files.

    Features:
    - Multi-threaded processing
    - Progress callbacks
    - Resume capability
    - Error handling and logging

    Example:
        >>> batch = BatchProcessor(input_dir="audio/", output_dir="output/")
        >>> batch.set_transform(transform_engine.compute)
        >>> result = batch.process(progress_callback=update_ui)
    """

    def __init__(
        self,
        input_dir: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        recursive: bool = True,
        file_patterns: Optional[List[str]] = None,
        max_workers: int = 4
    ):
        """
        Initialize the batch processor.

        Args:
            input_dir: Directory containing input audio files
            output_dir: Directory for output images
            recursive: Search subdirectories
            file_patterns: List of file patterns to match (e.g., ['*.wav', '*.mp3'])
            max_workers: Maximum number of parallel workers
        """
        self.input_dir = Path(input_dir) if input_dir else None
        self.output_dir = Path(output_dir) if output_dir else None
        self.recursive = recursive
        self.file_patterns = file_patterns or ['*.wav', '*.mp3', '*.flac', '*.ogg']
        self.max_workers = max_workers

        self._transform_func: Optional[Callable] = None
        self._save_func: Optional[Callable] = None
        self._jobs: List[BatchJob] = []
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Not paused by default

    def set_input_dir(self, path: Union[str, Path]) -> 'BatchProcessor':
        """Set input directory."""
        self.input_dir = Path(path)
        return self

    def set_output_dir(self, path: Union[str, Path]) -> 'BatchProcessor':
        """Set output directory."""
        self.output_dir = Path(path)
        return self

    def set_transform(self, transform_func: Callable) -> 'BatchProcessor':
        """
        Set the transform function.

        Args:
            transform_func: Function that takes (audio_path, output_path, **kwargs)
                           and processes a single file
        """
        self._transform_func = transform_func
        return self

    def set_save_function(self, save_func: Callable) -> 'BatchProcessor':
        """Set custom save function."""
        self._save_func = save_func
        return self

    def scan_files(self) -> List[Path]:
        """
        Scan input directory for audio files.

        Returns:
            List of audio file paths
        """
        if not self.input_dir:
            raise ValueError("Input directory not set")

        if not self.input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {self.input_dir}")

        files = []
        for pattern in self.file_patterns:
            if self.recursive:
                files.extend(self.input_dir.rglob(pattern))
            else:
                files.extend(self.input_dir.glob(pattern))

        # Also check for case variations
        for pattern in self.file_patterns:
            upper_pattern = pattern.upper()
            if self.recursive:
                files.extend(self.input_dir.rglob(upper_pattern))
            else:
                files.extend(self.input_dir.glob(upper_pattern))

        # Remove duplicates and sort
        files = sorted(set(files))
        return files

    def prepare_jobs(
        self,
        files: Optional[List[Path]] = None,
        output_suffix: str = '.png',
        preserve_structure: bool = True
    ) -> List[BatchJob]:
        """
        Prepare batch jobs from file list.

        Args:
            files: List of input files (or scan if None)
            output_suffix: Output file extension
            preserve_structure: Preserve directory structure in output

        Returns:
            List of BatchJob objects
        """
        if files is None:
            files = self.scan_files()

        if not self.output_dir:
            raise ValueError("Output directory not set")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        jobs = []
        for input_path in files:
            if preserve_structure and self.input_dir:
                # Preserve relative directory structure
                rel_path = input_path.relative_to(self.input_dir)
                output_path = self.output_dir / rel_path.with_suffix(output_suffix)
            else:
                output_path = self.output_dir / input_path.with_suffix(output_suffix).name

            jobs.append(BatchJob(
                input_path=input_path,
                output_path=output_path
            ))

        self._jobs = jobs
        return jobs

    def process(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        error_callback: Optional[Callable[[str, str], None]] = None,
        **transform_kwargs
    ) -> BatchResult:
        """
        Process all prepared jobs.

        Args:
            progress_callback: Called with (current, total, status_message)
            error_callback: Called with (file_path, error_message)
            **transform_kwargs: Additional arguments passed to transform function

        Returns:
            BatchResult with processing statistics
        """
        if not self._transform_func:
            raise ValueError("Transform function not set. Call set_transform() first.")

        if not self._jobs:
            self.prepare_jobs()

        result = BatchResult(total_files=len(self._jobs))
        start_time = time.time()

        self._stop_event.clear()

        def process_job(job: BatchJob) -> BatchJob:
            """Process a single job."""
            if self._stop_event.is_set():
                job.status = 'skipped'
                return job

            # Wait if paused
            self._pause_event.wait()

            job.status = 'processing'
            job_start = time.time()

            try:
                # Ensure output directory exists
                job.output_path.parent.mkdir(parents=True, exist_ok=True)

                # Execute transform
                self._transform_func(
                    str(job.input_path),
                    str(job.output_path),
                    **transform_kwargs
                )

                job.status = 'completed'
            except Exception as e:
                job.status = 'failed'
                job.error = str(e)
                if error_callback:
                    error_callback(str(job.input_path), str(e))

            job.processing_time = time.time() - job_start
            return job

        # Process with thread pool
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(process_job, job): job for job in self._jobs}

            for i, future in enumerate(as_completed(futures)):
                if self._stop_event.is_set():
                    break

                job = future.result()
                result.jobs.append(job)

                if job.status == 'completed':
                    result.successful += 1
                elif job.status == 'failed':
                    result.failed += 1
                    result.errors[str(job.input_path)] = job.error or "Unknown error"
                elif job.status == 'skipped':
                    result.skipped += 1

                if progress_callback:
                    progress_callback(
                        i + 1,
                        result.total_files,
                        f"Processed: {job.input_path.name}"
                    )

        result.total_time = time.time() - start_time
        return result

    def process_single(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        **transform_kwargs
    ) -> bool:
        """
        Process a single file.

        Args:
            input_path: Input audio file
            output_path: Output image path
            **transform_kwargs: Transform arguments

        Returns:
            True if successful
        """
        if not self._transform_func:
            raise ValueError("Transform function not set")

        try:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            self._transform_func(str(input_path), str(output_path), **transform_kwargs)
            return True
        except Exception as e:
            raise RuntimeError(f"Failed to process {input_path}: {e}")

    def stop(self):
        """Stop batch processing."""
        self._stop_event.set()

    def pause(self):
        """Pause batch processing."""
        self._pause_event.clear()

    def resume(self):
        """Resume batch processing."""
        self._pause_event.set()

    def is_paused(self) -> bool:
        """Check if processing is paused."""
        return not self._pause_event.is_set()

    def get_progress(self) -> Dict[str, int]:
        """Get current progress."""
        completed = sum(1 for j in self._jobs if j.status == 'completed')
        failed = sum(1 for j in self._jobs if j.status == 'failed')
        pending = sum(1 for j in self._jobs if j.status == 'pending')
        processing = sum(1 for j in self._jobs if j.status == 'processing')

        return {
            'total': len(self._jobs),
            'completed': completed,
            'failed': failed,
            'pending': pending,
            'processing': processing
        }

    def clear_jobs(self):
        """Clear all jobs."""
        self._jobs.clear()

    def get_failed_jobs(self) -> List[BatchJob]:
        """Get list of failed jobs."""
        return [j for j in self._jobs if j.status == 'failed']

    def retry_failed(
        self,
        progress_callback: Optional[Callable] = None,
        **transform_kwargs
    ) -> BatchResult:
        """Retry failed jobs."""
        failed_jobs = self.get_failed_jobs()

        # Reset status
        for job in failed_jobs:
            job.status = 'pending'
            job.error = None

        # Store original jobs and replace with failed ones
        original_jobs = self._jobs
        self._jobs = failed_jobs

        result = self.process(progress_callback, **transform_kwargs)

        # Restore original jobs with updated statuses
        self._jobs = original_jobs
        return result
