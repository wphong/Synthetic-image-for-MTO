#!/usr/bin/env python3
"""
Dataset Builder for MTO 4-Corner Synthetic Data - GPU Accelerated

GPU acceleration for:
- Faster defect generation
- Batch image processing
- Faster corner extraction and composite creation
"""

import os
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import glob
from pathlib import Path

# Try to import PyTorch
try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not installed. GPU acceleration disabled.")

# Fallback imports
import cv2

# Import CPU version modules
from deformation_engine import (
    DeformationPipeline, DefectSeverity, LithoDeformation, ProcessDefects
)


@dataclass
class DatasetConfig:
    """Configuration for dataset generation"""
    output_dir: str = "mto_4corner_dataset"
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    samples_per_pattern: int = 5
    corner_size: int = 256
    image_size: Tuple[int, int] = (1024, 1024)
    random_seed: int = 42
    
    # 4-corner composite options
    create_composite: bool = True
    composite_spacing: int = 20
    
    # GPU options
    use_gpu: bool = True
    gpu_device: str = "cuda:0"
    batch_size: int = 8  # Process multiple images at once


class GPUDatasetBuilder:
    """
    GPU-accelerated synthetic data generation pipeline
    """
    
    def __init__(self, config: DatasetConfig = None):
        self.config = config or DatasetConfig()
        self.deformation_pipeline = DeformationPipeline(seed=self.config.random_seed)
        self.metadata = []
        
        np.random.seed(self.config.random_seed)
        
        # Setup GPU
        if TORCH_AVAILABLE and self.config.use_gpu:
            self.device = torch.device(self.config.gpu_device if torch.cuda.is_available() else "cpu")
            self.use_gpu = torch.cuda.is_available()
        else:
            self.device = torch.device("cpu")
            self.use_gpu = False
        
        print(f"Dataset Builder using: {self.device}")
        
        # Setup directory structure
        self._setup_directories()
    
    def _setup_directories(self):
        """Create dataset directory structure"""
        dirs = [
            self.config.output_dir,
            f"{self.config.output_dir}/images",
            f"{self.config.output_dir}/images/train",
            f"{self.config.output_dir}/images/train/normal",
            f"{self.config.output_dir}/images/train/defective",
            f"{self.config.output_dir}/images/train/defective/critical",
            f"{self.config.output_dir}/images/train/defective/major",
            f"{self.config.output_dir}/images/train/defective/minor",
            f"{self.config.output_dir}/images/val",
            f"{self.config.output_dir}/images/val/normal",
            f"{self.config.output_dir}/images/val/defective",
            f"{self.config.output_dir}/images/val/defective/critical",
            f"{self.config.output_dir}/images/val/defective/major",
            f"{self.config.output_dir}/images/val/defective/minor",
            f"{self.config.output_dir}/images/test",
            f"{self.config.output_dir}/images/test/normal",
            f"{self.config.output_dir}/images/test/defective",
            f"{self.config.output_dir}/images/test/defective/critical",
            f"{self.config.output_dir}/images/test/defective/major",
            f"{self.config.output_dir}/images/test/defective/minor",
            f"{self.config.output_dir}/annotations",
            f"{self.config.output_dir}/metadata",
        ]
        
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    def load_clean_images(self, image_dir: str, pattern: str = "*.png") -> List[np.ndarray]:
        """Load clean pattern images"""
        image_paths = glob.glob(os.path.join(image_dir, pattern))
        images = []
        
        print(f"Loading clean images from: {image_dir}")
        
        if self.use_gpu:
            # Load in batches for GPU
            for i in range(0, len(image_paths), self.config.batch_size):
                batch_paths = image_paths[i:i+self.config.batch_size]
                batch_images = []
                
                for path in batch_paths:
                    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                    if img is None:
                        continue
                    
                    if len(img.shape) == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                    elif img.shape[2] == 4:
                        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                    else:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    batch_images.append(img)
                
                images.extend(batch_images)
        else:
            # CPU loading
            for path in image_paths:
                img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                images.append(img)
        
        color_info = "RGB" if len(images) > 0 and len(images[0].shape) == 3 else "Grayscale"
        print(f"Loaded {len(images)} clean images ({color_info})")
        
        return images
    
    def extract_corners_gpu(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract 4 corner regions using GPU (if available)"""
        
        if not self.use_gpu:
            # Fallback to CPU
            return self.extract_corners(image)
        
        h, w = image.shape[:2]
        size = self.config.corner_size
        
        # Convert to tensor
        if len(image.shape) == 3:
            img_tensor = torch.from_numpy(image).permute(2, 0, 1).float().to(self.device)
        else:
            img_tensor = torch.from_numpy(image).float().unsqueeze(0).to(self.device)
        
        # Extract corners using advanced indexing (GPU accelerated)
        corners = {
            'TL': img_tensor[:, 0:size, 0:size],
            'TR': img_tensor[:, 0:size, w-size:w],
            'BL': img_tensor[:, h-size:h, 0:size],
            'BR': img_tensor[:, h-size:h, w-size:w],
        }
        
        # Convert back to numpy
        result = {}
        for name, corner_tensor in corners.items():
            if len(image.shape) == 3:
                corner_np = corner_tensor.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
            else:
                corner_np = corner_tensor.squeeze(0).cpu().numpy().astype(np.uint8)
            result[name] = corner_np
        
        return result
    
    def extract_corners(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract 4 corner regions (CPU version)"""
        h, w = image.shape[:2]
        size = self.config.corner_size
        
        corners = {
            'TL': image[0:size, 0:size],
            'TR': image[0:size, w-size:w],
            'BL': image[h-size:h, 0:size],
            'BR': image[h-size:h, w-size:w],
        }
        
        return corners
    
    def create_composite_from_corners(self, corners: Dict[str, np.ndarray]) -> np.ndarray:
        """Create 4-corner composite image with white spacing"""
        corner_size = self.config.corner_size
        spacing = self.config.composite_spacing
        
        # Determine if RGB or grayscale
        sample_corner = corners['TL']
        is_rgb = len(sample_corner.shape) == 3
        
        # Calculate composite size: [corner][spacing][corner]
        composite_size = (corner_size * 2) + spacing
        
        # Create white background
        if is_rgb:
            composite = np.ones((composite_size, composite_size, 3), dtype=np.uint8) * 255
        else:
            composite = np.ones((composite_size, composite_size), dtype=np.uint8) * 255
        
        # Place corners
        positions = {
            'TL': (0, 0),
            'TR': (corner_size + spacing, 0),
            'BL': (0, corner_size + spacing),
            'BR': (corner_size + spacing, corner_size + spacing),
        }
        
        for corner_name, (x, y) in positions.items():
            composite[y:y+corner_size, x:x+corner_size] = corners[corner_name]
        
        return composite
    
    def generate_samples(self, clean_images: List[np.ndarray]) -> List[Dict]:
        """Generate synthetic samples with defects (GPU accelerated where possible)"""
        all_samples = []
        
        print(f"\nGenerating samples ({self.config.samples_per_pattern} per image)...")
        
        for img_idx, clean_img in enumerate(clean_images):
            # Extract corners from clean image
            if self.use_gpu:
                corners = self.extract_corners_gpu(clean_img)
            else:
                corners = self.extract_corners(clean_img)
            
            # Generate one normal sample (no defects)
            if self.config.create_composite:
                composite = self.create_composite_from_corners(corners)
                sample = {
                    'image': composite,
                    'label': 'normal',
                    'severity': 'normal',
                    'defects': [],
                    'source_idx': img_idx,
                    'corner': 'composite',
                    'sample_idx': 0
                }
                all_samples.append(sample)
            else:
                for corner_name, corner_img in corners.items():
                    sample = {
                        'image': corner_img,
                        'label': 'normal',
                        'severity': 'normal',
                        'defects': [],
                        'source_idx': img_idx,
                        'corner': corner_name,
                        'sample_idx': 0
                    }
                    all_samples.append(sample)
            
            # Generate defective samples
            for sample_idx in range(1, self.config.samples_per_pattern):
                # Apply deformation to full image (CPU - complex operations)
                deformed, metadata = self.deformation_pipeline.apply_deformation(clean_img)
                
                # Extract corners from deformed image
                if self.use_gpu:
                    deformed_corners = self.extract_corners_gpu(deformed)
                else:
                    deformed_corners = self.extract_corners(deformed)
                
                if self.config.create_composite:
                    composite = self.create_composite_from_corners(deformed_corners)
                    sample = {
                        'image': composite,
                        'label': 'defective' if metadata['severity'] != 'normal' else 'normal',
                        'severity': metadata['severity'],
                        'defects': metadata['defects'],
                        'source_idx': img_idx,
                        'corner': 'composite',
                        'sample_idx': sample_idx
                    }
                    all_samples.append(sample)
                else:
                    for corner_name, corner_img in deformed_corners.items():
                        sample = {
                            'image': corner_img,
                            'label': 'defective' if metadata['severity'] != 'normal' else 'normal',
                            'severity': metadata['severity'],
                            'defects': metadata['defects'],
                            'source_idx': img_idx,
                            'corner': corner_name,
                            'sample_idx': sample_idx
                        }
                        all_samples.append(sample)
            
            if (img_idx + 1) % 10 == 0:
                print(f"  Processed {img_idx + 1}/{len(clean_images)} images")
        
        print(f"Generated {len(all_samples)} total samples")
        
        return all_samples
    
    def split_dataset(self, samples: List[Dict]) -> Dict[str, List[Dict]]:
        """Split dataset into train/val/test"""
        print("\n[3/4] Splitting dataset...")
        
        np.random.shuffle(samples)
        
        n_samples = len(samples)
        n_train = int(n_samples * self.config.train_ratio)
        n_val = int(n_samples * self.config.val_ratio)
        
        splits = {
            'train': samples[:n_train],
            'val': samples[n_train:n_train+n_val],
            'test': samples[n_train+n_val:]
        }
        
        print("\nDataset split:")
        for split_name, split_samples in splits.items():
            print(f"  {split_name.capitalize()}: {len(split_samples)} samples ({len(split_samples)/n_samples*100:.0f}%)")
        
        return splits
    
    def save_dataset(self, splits: Dict[str, List[Dict]]):
        """Save dataset to disk"""
        print("\n[4/4] Saving dataset...")
        
        annotations = {split: [] for split in splits.keys()}
        statistics = {split: {'total': 0, 'labels': {}, 'severities': {}} 
                     for split in splits.keys()}
        
        print("\nSaving dataset...")
        for split_name, samples in splits.items():
            print(f"  Saving {split_name} split...")
            
            for idx, sample in enumerate(samples):
                # Determine save path based on label and severity
                label = sample['label']
                severity = sample['severity']
                corner = sample['corner']
                
                if label == 'normal':
                    subdir = 'normal'
                else:
                    subdir = f'defective/{severity}'
                
                filename = f"img_{idx:06d}_{corner}.png"
                rel_path = f"images/{split_name}/{subdir}/{filename}"
                full_path = os.path.join(self.config.output_dir, rel_path)
                
                # Save image
                img = sample['image']
                if len(img.shape) == 3:
                    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                else:
                    img_bgr = img
                cv2.imwrite(full_path, img_bgr)
                
                # Create annotation
                annotation = {
                    'file_path': rel_path,
                    'label': label,
                    'severity': severity,
                    'corner': corner,
                    'defects': sample['defects']
                }
                annotations[split_name].append(annotation)
                
                # Update statistics
                statistics[split_name]['total'] += 1
                statistics[split_name]['labels'][label] = \
                    statistics[split_name]['labels'].get(label, 0) + 1
                statistics[split_name]['severities'][severity] = \
                    statistics[split_name]['severities'].get(severity, 0) + 1
        
        # Save annotations
        for split_name, anns in annotations.items():
            ann_path = os.path.join(self.config.output_dir, 'annotations', 
                                   f'{split_name}_annotations.json')
            with open(ann_path, 'w') as f:
                json.dump(anns, f, indent=2)
            print(f"  Saved {split_name} annotations: {ann_path}")
        
        # Save statistics
        stats_path = os.path.join(self.config.output_dir, 'metadata', 
                                 'dataset_statistics.json')
        with open(stats_path, 'w') as f:
            json.dump(statistics, f, indent=2)
        
        # Print statistics
        print("\nDataset Statistics:")
        for split_name, stats in statistics.items():
            print(f"\n{split_name.upper()}:")
            print(f"  Total samples: {stats['total']}")
            print(f"  Label distribution: {stats['labels']}")
            print(f"  Severity distribution: {stats['severities']}")
        
        print(f"\nDataset saved to: {self.config.output_dir}")
    
    def build(self, image_dir: str):
        """Complete pipeline: load → generate → split → save"""
        print("=" * 70)
        print("MTO 4-Corner Synthetic Dataset Builder (GPU Accelerated)")
        print("=" * 70)
        
        # Load clean images
        print("\n[1/4] Loading clean images...")
        clean_images = self.load_clean_images(image_dir)
        
        if len(clean_images) == 0:
            raise ValueError(f"No images found in {image_dir}")
        
        # Generate samples
        print("\n[2/4] Generating synthetic samples...")
        samples = self.generate_samples(clean_images)
        
        # Split dataset
        splits = self.split_dataset(samples)
        
        # Save
        self.save_dataset(splits)
        
        print("\n" + "=" * 70)
        print("Dataset generation complete!")
        print(f"Output directory: {self.config.output_dir}")
        print("\nNext steps:")
        print("1. Review sample images in images/ directories")
        print("2. Check dataset statistics in metadata/")
        print("3. Use annotations/*.json for ML training")
        print("=" * 70)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Build MTO 4-Corner synthetic dataset (GPU Accelerated)"
    )
    parser.add_argument("--input", "-i", required=True,
                       help="Directory containing clean rendered GDS images")
    parser.add_argument("--output", "-o", default="mto_4corner_dataset",
                       help="Output directory for dataset")
    parser.add_argument("--samples", "-s", type=int, default=5,
                       help="Number of samples per pattern")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    parser.add_argument("--composite", dest="composite", action="store_true",
                       help="Create 4-corner composite images")
    parser.add_argument("--no-composite", dest="composite", action="store_false",
                       help="Save individual corner images instead of composite")
    parser.set_defaults(composite=True)
    parser.add_argument("--spacing", type=int, default=20,
                       help="White spacing between corners in composite (pixels)")
    parser.add_argument("--no-gpu", action="store_true",
                       help="Disable GPU acceleration")
    
    args = parser.parse_args()
    
    # Create config
    config = DatasetConfig(
        output_dir=args.output,
        samples_per_pattern=args.samples,
        random_seed=args.seed,
        create_composite=args.composite,
        composite_spacing=args.spacing,
        use_gpu=not args.no_gpu
    )
    
    # Check GPU
    if config.use_gpu and not TORCH_AVAILABLE:
        print("⚠️  PyTorch not installed. GPU acceleration disabled.")
        config.use_gpu = False
    
    if config.use_gpu and not torch.cuda.is_available():
        print("⚠️  CUDA not available. Falling back to CPU.")
        config.use_gpu = False
    
    # Build dataset
    import time
    start_time = time.time()
    
    builder = GPUDatasetBuilder(config)
    builder.build(args.input)
    
    elapsed_time = time.time() - start_time
    print(f"\n✓ Completed in {elapsed_time:.1f} seconds")
    
    return 0


if __name__ == "__main__":
    exit(main())
