"""
Data Pipeline for Nexus3D
=========================

Efficient image loading, preprocessing, and batching with
memory-aware operations.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Tuple, Optional, Iterator
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import threading
from src.logging_system import get_logger, increment_metric
from src.memory_manager import MemoryManager

logger = get_logger(__name__)


@dataclass
class ImageMetadata:
    """Metadata for a single image."""

    path: str
    filename: str
    width: int
    height: int
    size_bytes: int
    timestamp: Optional[float] = None


class ImageLoader:
    """Efficient image loading with parallel processing."""

    def __init__(
        self,
        num_threads: int = 4,
        target_size: Optional[int] = None,
    ):
        """
        Initialize image loader.

        Args:
            num_threads: Number of loading threads
            target_size: Target resolution (will resize if provided, rounded to multiple of 14)
        """
        self.num_threads = num_threads
        # DA3 requires dimensions to be multiples of patch size (14)
        if target_size is not None:
            patch_size = 14
            self.target_size = (target_size // patch_size) * patch_size
            if self.target_size != target_size:
                logger.info(f"Adjusted target_size: {target_size} -> {self.target_size} (multiple of 14)")
        else:
            self.target_size = None
        self._executor = ThreadPoolExecutor(max_workers=num_threads)

    def discover_images(self, image_dir: str) -> List[ImageMetadata]:
        """
        Discover all images in directory.

        Args:
            image_dir: Directory containing images

        Returns:
            List of image metadata
        """
        image_dir = Path(image_dir)
        if not image_dir.exists():
            raise ValueError(f"Image directory does not exist: {image_dir}")

        supported_formats = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        images = []

        for img_path in sorted(image_dir.rglob("*")):
            if img_path.suffix.lower() in supported_formats:
                try:
                    size_bytes = img_path.stat().st_size

                    # Quick dimension read
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        height, width = img.shape[:2]

                        images.append(
                            ImageMetadata(
                                path=str(img_path),
                                filename=img_path.name,
                                width=width,
                                height=height,
                                size_bytes=size_bytes,
                            )
                        )
                except Exception as e:
                    logger.warning(f"Failed to read image {img_path}: {e}")

        logger.info(f"Discovered {len(images)} images in {image_dir}")
        increment_metric("images_discovered", len(images))
        return images

    def load_image(self, path: str) -> Optional[np.ndarray]:
        """
        Load single image.

        Args:
            path: Image path

        Returns:
            Image array (BGR) or None if failed
        """
        try:
            img = cv2.imread(str(path))
            if img is None:
                logger.warning(f"Failed to load image: {path}")
                return None

            if self.target_size:
                h, w = img.shape[:2]
                if h != self.target_size or w != self.target_size:
                    img = cv2.resize(
                        img, (self.target_size, self.target_size),
                        interpolation=cv2.INTER_AREA
                    )

            increment_metric("images_loaded", 1)
            return img
        except Exception as e:
            logger.error(f"Error loading image {path}: {e}")
            return None

    def load_batch(self, paths: List[str]) -> List[np.ndarray]:
        """
        Load batch of images in parallel.

        Args:
            paths: List of image paths

        Returns:
            List of loaded images
        """
        futures = [self._executor.submit(self.load_image, p) for p in paths]
        images = [f.result() for f in futures]
        return [img for img in images if img is not None]

    def to_tensor(self, image: np.ndarray, device: str = "cpu") -> torch.Tensor:
        """
        Convert image to tensor.

        Args:
            image: BGR image array (H, W, 3)
            device: Device to place tensor on

        Returns:
            Normalized tensor (1, 3, H, W) in RGB
        """
        # BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        # (H, W, 3) -> (3, H, W)
        image = np.transpose(image, (2, 0, 1))
        # -> (1, 3, H, W)
        tensor = torch.from_numpy(image[None]).to(device)
        return tensor

    def shutdown(self):
        """Shutdown executor."""
        self._executor.shutdown(wait=True)


class BatchProcessor:
    """Process data in memory-aware batches."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        batch_size: int = 25,
        prefetch_amount: int = 2,
    ):
        """
        Initialize batch processor.

        Args:
            memory_manager: Memory management system
            batch_size: Images per batch
            prefetch_amount: Number of batches to prefetch
        """
        self.memory_manager = memory_manager
        self.batch_size = batch_size
        self.prefetch_amount = prefetch_amount
        self._image_loader = ImageLoader(num_threads=4)

    def process_images(
        self, image_paths: List[str], device: str = "cpu"
    ) -> Iterator[Tuple[List[torch.Tensor], List[str]]]:
        """
        Process images in adaptive batches.

        Args:
            image_paths: List of image paths
            device: PyTorch device

        Yields:
            (batch_tensors, batch_paths)
        """
        logger.info(f"Processing {len(image_paths)} images in batches of ~{self.batch_size}")

        for chunk, stats in self.memory_manager.adaptive_load(
            image_paths, target_chunk_size=self.batch_size
        ):
            try:
                # Load images
                img_arrays = self._image_loader.load_batch(chunk)
                if not img_arrays:
                    logger.warning(f"Batch produced no valid images")
                    continue

                # Convert to tensors
                batch_tensors = [
                    self._image_loader.to_tensor(img, device) for img in img_arrays
                ]

                # Stack into single tensor for efficiency
                batch_tensor = torch.cat(batch_tensors, dim=0)

                logger.debug(
                    f"Batch loaded: {len(batch_tensors)} images, "
                    f"GPU: {stats.gpu_percent:.1%}, "
                    f"CPU: {stats.cpu_percent:.1%}"
                )

                yield batch_tensor, chunk

                # Clear GPU cache after batch
                self.memory_manager.clear_gpu_cache()

            except Exception as e:
                logger.error(f"Error processing batch: {e}")
                continue

    def shutdown(self):
        """Cleanup resources."""
        self._image_loader.shutdown()
