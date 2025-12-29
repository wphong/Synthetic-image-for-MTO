#!/usr/bin/env python3
"""
Dataset Builder for MTO 4-Corner Synthetic Data

Orchestrates the complete pipeline:
1. Generate/load GDS patterns
2. Render to images
3. Apply deformations
4. Organize and annotate dataset
"""

import os
import json
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import glob
from pathlib import Path

# Import our modules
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
    create_composite: bool = True  # Create 4-corner composite images
    composite_spacing: int = 20    # White spacing between corners (pixels)


class DatasetBuilder:
    """
    Orchestrate complete synthetic data generation pipeline
    """
    
    def __init__(self, config: DatasetConfig = None):
        self.config = config or DatasetConfig()
        self.deformation_pipeline = DeformationPipeline(seed=self.config.random_seed)
        self.metadata = []
        
        np.random.seed(self.config.random_seed)
        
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
        """
        Load clean pattern images from directory
        Supports both RGB (multi-layer) and grayscale (single layer) images
        
        Args:
            image_dir: Directory containing rendered GDS images
            pattern: File pattern to match
        
        Returns:
            List of clean images (can be RGB or grayscale)
        """
        image_paths = glob.glob(os.path.join(image_dir, pattern))
        images = []
        
        print(f"Loading clean images from: {image_dir}")
        for img_path in image_paths:
            # Try loading as color first (for multi-layer GDS)
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img is not None:
                # Convert BGR to RGB for consistency
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                images.append(img)
            else:
                # Fallback to grayscale
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(img)
        
        if images:
            is_rgb = len(images[0].shape) == 3
            print(f"Loaded {len(images)} clean images ({'RGB' if is_rgb else 'Grayscale'})")
        else:
            print(f"No images loaded from {image_dir}")
        
        return images
    
    def extract_corners(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract 4 corner regions from image"""
        h, w = image.shape[:2]
        size = self.config.corner_size
        
        corners = {
            'TL': image[0:size, 0:size],
            'TR': image[0:size, w-size:w],
            'BL': image[h-size:h, 0:size],
            'BR': image[h-size:h, w-size:w]
        }
        
        return corners
    
    def create_composite_from_corners(self, corners: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Create 4-corner composite image with white spacing
        
        Layout:
            [TL]  [spacing]  [TR]
            [spacing] [spacing] [spacing]
            [BL]  [spacing]  [BR]
        
        Args:
            corners: Dict with keys 'TL', 'TR', 'BL', 'BR'
        
        Returns:
            Composite image with white cross spacing
        """
        corner_size = self.config.corner_size
        spacing = self.config.composite_spacing
        
        # Determine if RGB or grayscale
        sample_corner = corners['TL']
        is_rgb = len(sample_corner.shape) == 3
        
        # Calculate composite size
        # Layout: [corner][spacing][corner] in both dimensions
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
        """
        Generate synthetic samples with deformations
        
        Args:
            clean_images: List of clean pattern images
        
        Returns:
            List of sample dictionaries
        """
        print(f"\nGenerating samples ({self.config.samples_per_pattern} per image)...")
        
        all_samples = []
        
        for img_idx, clean_img in enumerate(clean_images):
            # Extract corners from clean image
            corners = self.extract_corners(clean_img)
            
            # Generate one normal sample (no defects)
            if self.config.create_composite:
                # Create composite image with 4 corners
                composite = self.create_composite_from_corners(corners)
                sample = {
                    'image': composite,
                    'label': 'normal',
                    'severity': 'normal',
                    'defects': [],
                    'source_idx': img_idx,
                    'corner': 'composite',  # Mark as composite
                    'sample_idx': 0
                }
                all_samples.append(sample)
            else:
                # Save individual corners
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
                # Apply deformation to full image
                deformed, metadata = self.deformation_pipeline.apply_deformation(clean_img)
                
                # Extract corners from deformed image
                deformed_corners = self.extract_corners(deformed)
                
                if self.config.create_composite:
                    # Create composite image with 4 corners
                    composite = self.create_composite_from_corners(deformed_corners)
                    sample = {
                        'image': composite,
                        'label': 'defective' if metadata['severity'] != 'normal' else 'normal',
                        'severity': metadata['severity'],
                        'defects': metadata['defects'],
                        'source_idx': img_idx,
                        'corner': 'composite',  # Mark as composite
                        'sample_idx': sample_idx
                    }
                    all_samples.append(sample)
                else:
                    # Save individual corners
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
    
    def split_dataset(self, samples: List[Dict]) -> Tuple[List, List, List]:
        """
        Split samples into train/val/test sets
        
        Args:
            samples: List of all samples
        
        Returns:
            Tuple of (train_samples, val_samples, test_samples)
        """
        # Shuffle samples
        indices = np.random.permutation(len(samples))
        
        # Calculate split points
        n_train = int(len(samples) * self.config.train_ratio)
        n_val = int(len(samples) * self.config.val_ratio)
        
        # Split
        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]
        
        train_samples = [samples[i] for i in train_idx]
        val_samples = [samples[i] for i in val_idx]
        test_samples = [samples[i] for i in test_idx]
        
        print(f"\nDataset split:")
        print(f"  Train: {len(train_samples)} samples ({self.config.train_ratio*100:.0f}%)")
        print(f"  Val:   {len(val_samples)} samples ({self.config.val_ratio*100:.0f}%)")
        print(f"  Test:  {len(test_samples)} samples ({self.config.test_ratio*100:.0f}%)")
        
        return train_samples, val_samples, test_samples
    
    def save_sample(self, sample: Dict, split: str, sample_id: int) -> str:
        """
        Save individual sample to disk
        Handles both RGB and grayscale images
        
        Args:
            sample: Sample dictionary
            split: 'train', 'val', or 'test'
            sample_id: Unique sample ID
        
        Returns:
            Path to saved image
        """
        # Determine subdirectory based on label and severity
        if sample['label'] == 'normal':
            subdir = f"{self.config.output_dir}/images/{split}/normal"
        else:
            severity = sample['severity']
            subdir = f"{self.config.output_dir}/images/{split}/defective/{severity}"
        
        # Generate filename
        filename = f"img_{sample_id:06d}_{sample['corner']}.png"
        filepath = os.path.join(subdir, filename)
        
        # Save image (handle both RGB and grayscale)
        img = sample['image']
        if len(img.shape) == 3:  # RGB
            # Convert RGB back to BGR for OpenCV
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(filepath, img_bgr)
        else:  # Grayscale
            cv2.imwrite(filepath, img)
        
        return filepath
    
    def save_dataset(self, train_samples: List[Dict], val_samples: List[Dict],
                    test_samples: List[Dict]):
        """
        Save complete dataset to disk with annotations
        """
        print("\nSaving dataset...")
        
        # Save images and collect metadata
        all_samples = {
            'train': train_samples,
            'val': val_samples,
            'test': test_samples
        }
        
        annotations = {
            'train': [],
            'val': [],
            'test': []
        }
        
        sample_id = 0
        
        for split, samples in all_samples.items():
            print(f"  Saving {split} split...")
            
            for sample in samples:
                # Save image
                filepath = self.save_sample(sample, split, sample_id)
                
                # Create annotation
                annotation = {
                    'sample_id': sample_id,
                    'file_path': filepath,
                    'label': sample['label'],
                    'severity': sample['severity'],
                    'defects': sample['defects'],
                    'corner': sample['corner'],
                    'source_idx': sample['source_idx'],
                    'sample_idx': sample['sample_idx']
                }
                
                annotations[split].append(annotation)
                sample_id += 1
        
        # Save annotations as JSON
        for split, annots in annotations.items():
            annot_path = f"{self.config.output_dir}/annotations/{split}_annotations.json"
            with open(annot_path, 'w') as f:
                json.dump(annots, f, indent=2)
            print(f"  Saved {split} annotations: {annot_path}")
        
        # Save dataset statistics
        self._save_statistics(annotations)
        
        # Save config
        config_path = f"{self.config.output_dir}/dataset_config.json"
        with open(config_path, 'w') as f:
            json.dump(asdict(self.config), f, indent=2)
        
        print(f"\nDataset saved to: {self.config.output_dir}")
    
    def _save_statistics(self, annotations: Dict):
        """Generate and save dataset statistics"""
        stats = {
            'generation_date': datetime.now().isoformat(),
            'config': asdict(self.config),
            'splits': {}
        }
        
        for split, annots in annotations.items():
            # Count by label
            label_counts = {}
            for ann in annots:
                label = ann['label']
                label_counts[label] = label_counts.get(label, 0) + 1
            
            # Count by severity
            severity_counts = {}
            for ann in annots:
                severity = ann['severity']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
            
            # Count defect types
            defect_type_counts = {}
            for ann in annots:
                for defect in ann['defects']:
                    dtype = defect['type']
                    defect_type_counts[dtype] = defect_type_counts.get(dtype, 0) + 1
            
            stats['splits'][split] = {
                'total_samples': len(annots),
                'label_distribution': label_counts,
                'severity_distribution': severity_counts,
                'defect_type_counts': defect_type_counts
            }
        
        # Save statistics
        stats_path = f"{self.config.output_dir}/metadata/dataset_statistics.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"\nDataset Statistics:")
        for split, split_stats in stats['splits'].items():
            print(f"\n{split.upper()}:")
            print(f"  Total samples: {split_stats['total_samples']}")
            print(f"  Label distribution: {split_stats['label_distribution']}")
            print(f"  Severity distribution: {split_stats['severity_distribution']}")
    
    def build_dataset(self, clean_image_dir: str):
        """
        Complete pipeline: load images → generate samples → split → save
        
        Args:
            clean_image_dir: Directory containing clean rendered GDS images
        """
        print("=" * 70)
        print("MTO 4-Corner Synthetic Dataset Builder")
        print("=" * 70)
        
        # Step 1: Load clean images
        print("\n[1/4] Loading clean images...")
        clean_images = self.load_clean_images(clean_image_dir)
        
        if not clean_images:
            print("Error: No clean images found!")
            return
        
        # Step 2: Generate samples with deformations
        print("\n[2/4] Generating synthetic samples...")
        samples = self.generate_samples(clean_images)
        
        # Step 3: Split dataset
        print("\n[3/4] Splitting dataset...")
        train_samples, val_samples, test_samples = self.split_dataset(samples)
        
        # Step 4: Save dataset
        print("\n[4/4] Saving dataset...")
        self.save_dataset(train_samples, val_samples, test_samples)
        
        print("\n" + "=" * 70)
        print("Dataset generation complete!")
        print(f"Output directory: {self.config.output_dir}")
        print("\nNext steps:")
        print("1. Review sample images in images/ directories")
        print("2. Check dataset statistics in metadata/")
        print("3. Use annotations/*.json for ML training")


def generate_synthetic_clean_images(output_dir: str, num_images: int = 20):
    """
    Generate realistic synthetic clean images simulating 2nm foundry layouts
    
    Features:
    - Multi-layer overlay (simulating M1-M5, Via, Poly)
    - Dense SRAM/logic cell patterns
    - Complex via stacks
    - Mixed pitch/width structures
    - Realistic 2nm process density
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Generating {num_images} realistic 2nm-style synthetic images...")
    
    for i in range(num_images):
        # Create multi-layer image (will accumulate all layers)
        img = np.zeros((1024, 1024), dtype=np.uint8)
        
        # Pattern type selection
        pattern_type = np.random.choice([
            'dense_sram', 'logic_cells', 'dense_routing', 
            'via_heavy', 'mixed_blocks'
        ])
        
        if pattern_type == 'dense_sram':
            # SRAM cell array - very dense, regular structure
            cell_width = np.random.randint(20, 35)
            cell_height = np.random.randint(30, 50)
            
            rows = 1024 // cell_height
            cols = 1024 // cell_width
            
            for row in range(rows):
                for col in range(cols):
                    x0 = col * cell_width
                    y0 = row * cell_height
                    
                    # Poly gates (vertical lines)
                    poly_width = max(2, cell_width // 8)
                    for pg in range(4):
                        px = x0 + pg * (cell_width // 4)
                        cv2.rectangle(img, (px, y0), (px + poly_width, y0 + cell_height), 200, -1)
                    
                    # Active regions (horizontal)
                    active_height = max(3, cell_height // 6)
                    for ar in range(3):
                        ay = y0 + ar * (cell_height // 3)
                        cv2.rectangle(img, (x0, ay), (x0 + cell_width, ay + active_height), 150, -1)
                    
                    # Metal 1 contacts
                    contact_size = max(2, min(poly_width, active_height))
                    for cx in range(2):
                        for cy in range(2):
                            cx_pos = x0 + cell_width // 4 + cx * (cell_width // 2)
                            cy_pos = y0 + cell_height // 4 + cy * (cell_height // 2)
                            cv2.rectangle(img, 
                                        (cx_pos, cy_pos), 
                                        (cx_pos + contact_size, cy_pos + contact_size), 
                                        255, -1)
        
        elif pattern_type == 'logic_cells':
            # Standard cell array with routing
            cell_height = np.random.randint(40, 70)
            num_rows = 1024 // cell_height
            
            for row in range(num_rows):
                y0 = row * cell_height
                
                # Variable width cells in each row
                x = 0
                while x < 1024:
                    cell_width = np.random.randint(30, 80)
                    
                    # Internal cell structure
                    # Poly lines
                    num_poly = np.random.randint(3, 7)
                    for p in range(num_poly):
                        px = x + (p + 1) * cell_width // (num_poly + 1)
                        poly_w = np.random.randint(2, 4)
                        cv2.rectangle(img, (px, y0), (px + poly_w, y0 + cell_height), 180, -1)
                    
                    # Metal routing (horizontal)
                    num_routes = np.random.randint(2, 5)
                    for r in range(num_routes):
                        ry = y0 + (r + 1) * cell_height // (num_routes + 1)
                        route_h = np.random.randint(3, 6)
                        cv2.rectangle(img, (x, ry), (x + cell_width, ry + route_h), 255, -1)
                    
                    # Vias
                    via_size = 3
                    for v in range(np.random.randint(4, 10)):
                        vx = x + np.random.randint(5, cell_width - 5)
                        vy = y0 + np.random.randint(5, cell_height - 5)
                        cv2.rectangle(img, (vx, vy), (vx + via_size, vy + via_size), 255, -1)
                    
                    x += cell_width
        
        elif pattern_type == 'dense_routing':
            # Multi-layer routing - very dense
            # Metal 1 (horizontal, fine pitch)
            m1_pitch = np.random.randint(8, 15)
            m1_width = np.random.randint(3, m1_pitch - 2)
            for y in range(0, 1024, m1_pitch):
                cv2.rectangle(img, (0, y), (1024, y + m1_width), 150, -1)
            
            # Metal 2 (vertical, fine pitch)
            m2_pitch = np.random.randint(8, 15)
            m2_width = np.random.randint(3, m2_pitch - 2)
            for x in range(0, 1024, m2_pitch):
                cv2.rectangle(img, (x, 0), (x + m2_width, 1024), 200, -1)
            
            # Metal 3 (horizontal, medium pitch)
            m3_pitch = np.random.randint(20, 40)
            m3_width = np.random.randint(5, 10)
            for y in range(0, 1024, m3_pitch):
                cv2.rectangle(img, (0, y), (1024, y + m3_width), 255, -1)
            
            # Via arrays at intersections
            via_density = 0.3  # 30% of intersections have vias
            for x in range(0, 1024, m2_pitch):
                for y in range(0, 1024, m1_pitch):
                    if np.random.random() < via_density:
                        via_size = np.random.randint(2, 5)
                        cv2.rectangle(img, (x, y), (x + via_size, y + via_size), 255, -1)
        
        elif pattern_type == 'via_heavy':
            # Via-dominated pattern (common in advanced nodes)
            base_pitch = np.random.randint(15, 30)
            
            # Base metal grid
            for x in range(0, 1024, base_pitch):
                cv2.rectangle(img, (x, 0), (x + 4, 1024), 180, -1)
            for y in range(0, 1024, base_pitch):
                cv2.rectangle(img, (0, y), (1024, y + 4), 180, -1)
            
            # Dense via arrays
            via_array_size = np.random.randint(3, 6)  # NxN via array
            via_pitch = np.random.randint(6, 10)
            
            for grid_x in range(0, 1024, base_pitch * 2):
                for grid_y in range(0, 1024, base_pitch * 2):
                    # Random via array placement
                    if np.random.random() < 0.7:
                        for vx in range(via_array_size):
                            for vy in range(via_array_size):
                                via_x = grid_x + vx * via_pitch
                                via_y = grid_y + vy * via_pitch
                                via_size = np.random.randint(3, 5)
                                if via_x + via_size < 1024 and via_y + via_size < 1024:
                                    cv2.rectangle(img, 
                                                (via_x, via_y), 
                                                (via_x + via_size, via_y + via_size), 
                                                255, -1)
        
        elif pattern_type == 'mixed_blocks':
            # Different density regions (realistic die layout)
            regions = [
                {'x': 0, 'y': 0, 'w': 512, 'h': 512, 'density': 'very_dense'},
                {'x': 512, 'y': 0, 'w': 512, 'h': 512, 'density': 'dense'},
                {'x': 0, 'y': 512, 'w': 512, 'h': 512, 'density': 'medium'},
                {'x': 512, 'y': 512, 'w': 512, 'h': 512, 'density': 'sparse'}
            ]
            
            for region in regions:
                x0, y0, w, h = region['x'], region['y'], region['w'], region['h']
                density = region['density']
                
                if density == 'very_dense':
                    pitch = 8
                    width = 3
                elif density == 'dense':
                    pitch = 15
                    width = 5
                elif density == 'medium':
                    pitch = 25
                    width = 8
                else:  # sparse
                    pitch = 40
                    width = 12
                
                # Horizontal lines
                for y in range(y0, y0 + h, pitch):
                    cv2.rectangle(img, (x0, y), (x0 + w, y + width), 200, -1)
                
                # Vertical lines
                for x in range(x0, x0 + w, pitch):
                    cv2.rectangle(img, (x, y0), (x + width, y0 + h), 200, -1)
                
                # Vias
                via_density_map = {
                    'very_dense': 0.5,
                    'dense': 0.4,
                    'medium': 0.2,
                    'sparse': 0.1
                }
                via_prob = via_density_map[density]
                
                for x in range(x0, x0 + w, pitch):
                    for y in range(y0, y0 + h, pitch):
                        if np.random.random() < via_prob:
                            via_size = np.random.randint(2, 5)
                            cv2.rectangle(img, (x, y), (x + via_size, y + via_size), 255, -1)
        
        # Add some random noise for realism
        noise = np.random.normal(0, 2, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Save
        output_path = os.path.join(output_dir, f"synthetic_2nm_{pattern_type}_{i:03d}.png")
        cv2.imwrite(output_path, img)
    
    print(f"Generated {num_images} realistic 2nm-style images in {output_dir}")


def main():
    """Main execution"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Build MTO 4-Corner synthetic dataset"
    )
    parser.add_argument("--input", "-i", 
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
    parser.set_defaults(composite=True)  # Default: create composite
    parser.add_argument("--spacing", type=int, default=20,
                       help="White spacing between corners in composite (pixels)")
    parser.add_argument("--generate-test-data", action="store_true",
                       help="Generate synthetic test data (no GDS needed)")
    
    args = parser.parse_args()
    
    # Generate test data if requested
    if args.generate_test_data:
        print("Generating synthetic test data...")
        generate_synthetic_clean_images("test_clean_images", num_images=20)
        args.input = "test_clean_images"
        print()
    
    # Check if input is provided
    if not args.input:
        parser.error("--input/-i is required unless --generate-test-data is used")
    
    # Create config
    config = DatasetConfig(
        output_dir=args.output,
        samples_per_pattern=args.samples,
        random_seed=args.seed,
        create_composite=args.composite,
        composite_spacing=args.spacing
    )
    
    # Build dataset
    builder = DatasetBuilder(config)
    builder.build_dataset(args.input)


if __name__ == "__main__":
    # For quick testing without command line args
    if len(os.sys.argv) == 1:
        print("Quick test mode: Generating synthetic data...")
        print()
        
        # Generate synthetic clean images
        generate_synthetic_clean_images("test_clean_images", num_images=10)
        
        # Build dataset
        config = DatasetConfig(
            output_dir="mto_4corner_dataset_demo",
            samples_per_pattern=3,
            random_seed=42
        )
        
        builder = DatasetBuilder(config)
        builder.build_dataset("test_clean_images")
    else:
        main()
