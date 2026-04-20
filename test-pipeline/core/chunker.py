from typing import List, Tuple
import numpy as np

class DatasetChunker:
    """
    Chunks a large dataset into overlapping segments to fit into VRAM.
    """
    def __init__(self, chunk_size: int, overlap: int):
        self.chunk_size = chunk_size
        self.overlap = overlap
        
        if self.overlap >= self.chunk_size:
            raise ValueError("Overlap must be strictly less than chunk_size.")

    def create_chunks(
        self, 
        image_paths: List[str], 
        extrinsics: np.ndarray, 
        intrinsics: np.ndarray
    ) -> List[Tuple[List[str], np.ndarray, np.ndarray]]:
        """
        Splits the dataset into overlapping chunks.
        """
        num_images = len(image_paths)
        if num_images == 0:
            raise ValueError("Cannot create chunks: image_paths is empty.")
        if len(extrinsics) != num_images or len(intrinsics) != num_images:
            raise ValueError("Length mismatch: image_paths, extrinsics, and intrinsics must have the same length.")
            
        step = self.chunk_size - self.overlap
        chunks = []
        
        for i in range(0, num_images, step):
            end = min(i + self.chunk_size, num_images)
            
            chunk_images = image_paths[i:end]
            chunk_ext = extrinsics[i:end]
            chunk_int = intrinsics[i:end]
            
            chunks.append((chunk_images, chunk_ext, chunk_int))
            
            if end == num_images:
                break
                
        return chunks
