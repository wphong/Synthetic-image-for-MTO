#!/usr/bin/env python3
"""
MTO-Realistic Pattern Generator for Foundry 4-Corner Shot Inspection

Supports two modes:
1. Calibre-based: SVRF → GDS → Calibre → Image extraction
2. Local mode: Direct numpy/cv2 image generation (no Calibre required)

Resolution: Configurable (default 0.2 um/pixel)
Shot size: 720 um x 720 um (real die coordinates)
"""

import numpy as np
import cv2
import os
import random
import argparse
from typing import Tuple, Dict
from config import MTOConfig, MTOScenario


class LayerPatternGenerator:
    """Generate realistic patterns for specific layers"""
    
    def __init__(self, config: MTOConfig):
        self.config = config
        self.size_pixels = config.physical.shot_size_pixels
    
    def generate_metal_layer(self, metal_num: int) -> np.ndarray:
        """
        Generate realistic metal layer pattern with irregular routing
        
        Features:
        - Irregular spacing (not uniform grid)
        - Jogs and corners (staircase routing)
        - Varying line widths (power vs signal)
        - Dense and sparse regions
        - More realistic chip layout
        """
        h, w = self.size_pixels, self.size_pixels
        layer = np.zeros((h, w), dtype=np.uint8)
        
        if metal_num <= 2:
            # Lower metal layers (M1, M2): Dense, irregular routing
            self._generate_irregular_routing(layer, 
                                            line_width_range=(3, 6),
                                            spacing_range=(6, 20),
                                            jog_probability=0.4,
                                            density=0.6)
        else:
            # Upper metal layers (M3+): Coarser, but still irregular
            self._generate_irregular_routing(layer,
                                            line_width_range=(6, 12),
                                            spacing_range=(15, 40),
                                            jog_probability=0.3,
                                            density=0.4,
                                            preferred_direction='horizontal' if metal_num % 2 == 1 else 'vertical')
        
        return layer
    
    def _generate_irregular_routing(self, layer: np.ndarray, 
                                   line_width_range: Tuple[int, int],
                                   spacing_range: Tuple[int, int],
                                   jog_probability: float = 0.3,
                                   density: float = 0.5,
                                   preferred_direction: str = None) -> None:
        """
        Generate irregular routing patterns (more realistic)
        
        Args:
            layer: Target layer to draw on
            line_width_range: (min, max) width in pixels
            spacing_range: (min, max) spacing in pixels
            jog_probability: Probability of creating jogs/corners
            density: Coverage density (0-1)
            preferred_direction: 'horizontal', 'vertical', or None (both)
        """
        h, w = layer.shape
        
        # Determine routing directions
        if preferred_direction == 'horizontal':
            directions = ['horizontal'] * 7 + ['vertical'] * 3
        elif preferred_direction == 'vertical':
            directions = ['vertical'] * 7 + ['horizontal'] * 3
        else:
            directions = ['horizontal', 'vertical']
        
        # Generate irregular horizontal routes
        if 'horizontal' in directions or preferred_direction is None:
            y = 0
            while y < h:
                # Irregular spacing
                spacing = np.random.randint(*spacing_range)
                y += spacing
                
                if y >= h:
                    break
                
                # Variable width
                width = np.random.randint(*line_width_range)
                
                # Draw line with possible jogs
                x = 0
                while x < w:
                    # Segment length
                    seg_len = np.random.randint(30, 150)
                    
                    # Draw segment
                    cv2.rectangle(layer, (x, y), (min(x + seg_len, w), y + width), 255, -1)
                    
                    # Maybe add jog (staircase)
                    if np.random.random() < jog_probability and x + seg_len < w:
                        jog_offset = np.random.randint(-10, 10)
                        jog_len = np.random.randint(5, 20)
                        new_y = max(0, min(h - width, y + jog_offset))
                        
                        # Vertical jog connector
                        cv2.rectangle(layer, (x + seg_len, min(y, new_y)), 
                                    (x + seg_len + width, max(y, new_y) + width), 255, -1)
                        y = new_y
                    
                    x += seg_len + np.random.randint(5, 15)
                
                # Random density: sometimes skip lines
                if np.random.random() > density:
                    y += spacing
        
        # Generate irregular vertical routes
        if 'vertical' in directions or preferred_direction is None:
            x = 0
            while x < w:
                # Irregular spacing
                spacing = np.random.randint(*spacing_range)
                x += spacing
                
                if x >= w:
                    break
                
                # Variable width
                width = np.random.randint(*line_width_range)
                
                # Draw line with possible jogs
                y = 0
                while y < h:
                    # Segment length
                    seg_len = np.random.randint(30, 150)
                    
                    # Draw segment
                    cv2.rectangle(layer, (x, y), (x + width, min(y + seg_len, h)), 255, -1)
                    
                    # Maybe add jog
                    if np.random.random() < jog_probability and y + seg_len < h:
                        jog_offset = np.random.randint(-10, 10)
                        jog_len = np.random.randint(5, 20)
                        new_x = max(0, min(w - width, x + jog_offset))
                        
                        # Horizontal jog connector
                        cv2.rectangle(layer, (min(x, new_x), y + seg_len),
                                    (max(x, new_x) + width, y + seg_len + width), 255, -1)
                        x = new_x
                    
                    y += seg_len + np.random.randint(5, 15)
                
                # Random density
                if np.random.random() > density:
                    x += spacing
    
    def generate_via_layer(self, via_num: int, density: str = 'high') -> np.ndarray:
        """
        Generate realistic via layer pattern
        
        Vias appear at metal routing intersections and connection points
        - Clustered around power/ground connections
        - Irregular spacing (not uniform grid)
        - Via arrays (2x2, 3x3) for power
        - Single vias for signals
        """
        h, w = self.size_pixels, self.size_pixels
        layer = np.zeros((h, w), dtype=np.uint8)
        
        # Via parameters
        via_size = np.random.randint(3, 6)
        
        if density == 'high':
            cluster_count = np.random.randint(40, 80)  # Number of via clusters
            via_per_cluster_range = (3, 12)
        else:
            cluster_count = np.random.randint(20, 40)
            via_per_cluster_range = (2, 8)
        
        # Generate via clusters (more realistic than uniform grid)
        for _ in range(cluster_count):
            # Random cluster center
            center_x = np.random.randint(0, w)
            center_y = np.random.randint(0, h)
            
            # Number of vias in this cluster
            via_count = np.random.randint(*via_per_cluster_range)
            
            # Cluster type: power (dense array) or signal (scattered)
            is_power = np.random.random() < 0.3  # 30% are power connections
            
            if is_power:
                # Power via: Dense array (2x2, 3x3, or 4x4)
                array_size = np.random.choice([2, 3, 4], p=[0.4, 0.4, 0.2])
                via_pitch = via_size + np.random.randint(2, 4)
                
                for vx in range(array_size):
                    for vy in range(array_size):
                        x = center_x + vx * via_pitch
                        y = center_y + vy * via_pitch
                        
                        if 0 <= x < w - via_size and 0 <= y < h - via_size:
                            cv2.rectangle(layer, (x, y), 
                                        (x + via_size, y + via_size), 255, -1)
            else:
                # Signal vias: Scattered around cluster center
                cluster_radius = np.random.randint(15, 40)
                
                for _ in range(via_count):
                    # Random position within cluster
                    angle = np.random.random() * 2 * np.pi
                    radius = np.random.random() * cluster_radius
                    
                    x = int(center_x + radius * np.cos(angle))
                    y = int(center_y + radius * np.sin(angle))
                    
                    if 0 <= x < w - via_size and 0 <= y < h - via_size:
                        cv2.rectangle(layer, (x, y),
                                    (x + via_size, y + via_size), 255, -1)
                        
                        # Sometimes add small array (2x1 or 1x2)
                        if np.random.random() < 0.2:
                            if np.random.random() < 0.5:
                                # Horizontal pair
                                x2 = x + via_size + 2
                                if x2 < w - via_size:
                                    cv2.rectangle(layer, (x2, y),
                                                (x2 + via_size, y + via_size), 255, -1)
                            else:
                                # Vertical pair
                                y2 = y + via_size + 2
                                if y2 < h - via_size:
                                    cv2.rectangle(layer, (x, y2),
                                                (x + via_size, y2 + via_size), 255, -1)
        
        return layer
    
    def generate_poly_layer(self) -> np.ndarray:
        """
        Generate poly gate layer (very fine pitch)
        Pixel-based: 6-12 pixels pitch (~1.2-2.4 um @ 0.2um/px)
        """
        h, w = self.size_pixels, self.size_pixels
        layer = np.zeros((h, w), dtype=np.uint8)
        
        # Very fine vertical lines (poly gates)
        pitch = np.random.randint(6, 12)
        width = np.random.randint(2, 4)
        
        for x in range(0, w, pitch):
            cv2.rectangle(layer, (x, 0), (x + width, h), 255, -1)
        
        return layer
    
    def generate_contact_layer(self) -> np.ndarray:
        """
        Generate contact layer
        Pixel-based: 10-18 pixels pitch, 3-5 pixels contacts
        (~2-3.6 um pitch @ 0.2um/px)
        """
        h, w = self.size_pixels, self.size_pixels
        layer = np.zeros((h, w), dtype=np.uint8)
        
        # Dense contact array
        pitch = np.random.randint(10, 18)
        contact_size = np.random.randint(3, 5)
        
        for y in range(0, h, pitch):
            for x in range(0, w, pitch):
                if np.random.random() < 0.6:
                    cv2.rectangle(layer, (x, y), 
                                (x + contact_size, y + contact_size), 255, -1)
        
        return layer


def generate_mto_shot(scenario: MTOScenario, config: MTOConfig) -> np.ndarray:
    """
    Generate single MTO shot image for given scenario
    
    Args:
        scenario: MTOScenario object
        config: MTOConfig object
    
    Returns:
        RGB image with specified layers (shot_size_pixels x shot_size_pixels x 3)
    """
    size = config.physical.shot_size_pixels
    rgb_image = np.zeros((size, size, 3), dtype=np.uint8)
    
    layer_gen = LayerPatternGenerator(config)
    
    for layer_name in scenario.layers:
        # Generate layer pattern
        if layer_name.startswith('M'):
            metal_num = int(layer_name[1])
            pattern = layer_gen.generate_metal_layer(metal_num)
        elif layer_name.startswith('VIA'):
            via_num = int(layer_name[3])
            pattern = layer_gen.generate_via_layer(via_num)
        elif layer_name == 'POLY':
            pattern = layer_gen.generate_poly_layer()
        elif layer_name == 'CONT':
            pattern = layer_gen.generate_contact_layer()
        else:
            continue
        
        # Apply color
        color = config.colors.get_color(layer_name)
        
        # Add to RGB image with proper blending
        for c in range(3):
            rgb_image[:, :, c] = np.clip(
                rgb_image[:, :, c].astype(float) + pattern * (color[c] / 255.0),
                0, 255
            ).astype(np.uint8)
    
    return rgb_image


def create_4corner_composite(corner_images: Dict[str, np.ndarray], 
                            config: MTOConfig) -> np.ndarray:
    """
    Create 4-corner composite image
    
    Layout:
        [TL]  [spacing]  [TR]
        [spacing] [spacing] [spacing]
        [BL]  [spacing]  [BR]
    
    Args:
        corner_images: Dict with keys 'TL', 'TR', 'BR', 'BL'
        config: MTOConfig object
    
    Returns:
        Composite RGB image
    """
    shot_size = config.physical.shot_size_pixels
    spacing = config.physical.composite_white_spacing
    composite_size = config.physical.composite_size_pixels
    
    # Create white background
    composite = np.ones((composite_size, composite_size, 3), dtype=np.uint8) * 255
    
    # Place corners
    positions = {
        'TL': (0, 0),
        'TR': (shot_size + spacing, 0),
        'BL': (0, shot_size + spacing),
        'BR': (shot_size + spacing, shot_size + spacing),
    }
    
    for corner, (x, y) in positions.items():
        if corner in corner_images:
            composite[y:y+shot_size, x:x+shot_size] = corner_images[corner]
    
    return composite


def generate_mto_dataset_local(config: MTOConfig, 
                              output_dir: str = None,
                              samples_per_scenario: int = None) -> str:
    """
    Generate complete MTO shot dataset (Local mode - no Calibre)
    
    Creates multiple samples for each MTO scenario
    """
    if output_dir is None:
        output_dir = config.workflow.OUTPUT_DIR_PATTERNS
    if samples_per_scenario is None:
        samples_per_scenario = config.dataset.SAMPLES_PER_SCENARIO
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nGenerating MTO-realistic dataset (Local mode)...")
    print(f"  Resolution:        {config.physical.PIXEL_SIZE_UM} um/pixel")
    print(f"  Shot size:         {config.physical.SHOT_SIZE_UM} um ({config.physical.shot_size_pixels} pixels)")
    print(f"  Scenarios:         {len(config.scenarios.SCENARIOS)}")
    print(f"  Samples/scenario:  {samples_per_scenario}")
    print(f"  Total images:      {len(config.scenarios.SCENARIOS) * samples_per_scenario}")
    print()
    
    image_count = 0
    
    for scenario in config.scenarios.SCENARIOS:
        print(f"Generating {scenario.name}: {scenario.description}")
        layers_str = ' + '.join(scenario.layers)
        print(f"  Layers: {layers_str}")
        
        for sample_idx in range(samples_per_scenario):
            # Generate shot
            image = generate_mto_shot(scenario, config)
            
            # Save
            filename = f"{scenario.name}_sample{sample_idx:02d}.png"
            filepath = os.path.join(output_dir, filename)
            cv2.imwrite(filepath, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
            image_count += 1
        
        print(f"  ✓ Generated {samples_per_scenario} samples")
    
    print()
    print(f"✓ Complete! Generated {image_count} MTO shot images")
    print(f"  Output directory: {output_dir}")
    print()
    print("Scenario distribution:")
    for scenario in config.scenarios.SCENARIOS:
        layers_str = '+'.join(scenario.layers)
        print(f"  {scenario.name:20s} ({layers_str}): {samples_per_scenario} images")
    
    return output_dir


def analyze_generated_images(directory: str, config: MTOConfig):
    """Analyze generated images for quality check"""
    import glob
    
    print("\n" + "="*80)
    print("Image Analysis")
    print("="*80)
    
    images = glob.glob(os.path.join(directory, "*.png"))
    
    if not images:
        print("  No images found!")
        return
    
    print(f"\nFound {len(images)} images. Analyzing first 5...")
    print()
    
    for img_path in images[:5]:
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        print(f"{os.path.basename(img_path)}:")
        print(f"  Size: {img_rgb.shape[1]} x {img_rgb.shape[0]} pixels")
        print(f"  Physical: {img_rgb.shape[1] * config.physical.PIXEL_SIZE_UM:.1f} x {img_rgb.shape[0] * config.physical.PIXEL_SIZE_UM:.1f} um")
        
        # Channel analysis
        for i, color in enumerate(['Red', 'Green', 'Blue']):
            channel = img_rgb[:, :, i]
            density = np.count_nonzero(channel) / channel.size * 100
            if density > 0:
                mean_val = channel[channel > 0].mean()
                print(f"  {color:6s}: {density:5.1f}% coverage, mean={mean_val:.0f}")
        
        # Unique colors
        unique_colors = len(np.unique(img_rgb.reshape(-1, 3), axis=0))
        print(f"  Unique colors: {unique_colors}")
        print()


def main():
    """Main entry point with command line arguments"""
    parser = argparse.ArgumentParser(
        description='MTO-Realistic Pattern Generator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate with default settings (local mode, 0.2 um/pixel)
  python mto_realistic_generator.py
  
  # Change resolution
  python mto_realistic_generator.py --resolution 0.1
  
  # Generate more samples
  python mto_realistic_generator.py --samples 10
  
  # Use Calibre workflow
  python mto_realistic_generator.py --mode calibre
        """
    )
    
    parser.add_argument('--mode', choices=['local', 'calibre'], default='local',
                      help='Generation mode: local (no Calibre) or calibre (SVRF/GDS)')
    parser.add_argument('--resolution', type=float, default=0.2,
                      help='Resolution in um/pixel (default: 0.2)')
    parser.add_argument('--samples', type=int, default=5,
                      help='Samples per scenario (default: 5)')
    parser.add_argument('--output', type=str, default=None,
                      help='Output directory (default: mto_patterns/)')
    parser.add_argument('--analyze', action='store_true',
                      help='Analyze generated images')
    
    args = parser.parse_args()
    
    # Create config
    config = MTOConfig()
    
    # Apply command line arguments
    config.physical.PIXEL_SIZE_UM = args.resolution
    config.workflow.USE_CALIBRE = (args.mode == 'calibre')
    
    # Print configuration
    print("=" * 80)
    print("MTO-Realistic Pattern Generator for Foundry 4-Corner Inspection")
    print("=" * 80)
    config.print_summary()
    
    # Validate
    try:
        config.validate()
    except ValueError as e:
        print(f"\nConfiguration Error: {e}")
        return 1
    
    # Generate based on mode
    if config.workflow.USE_CALIBRE:
        print("\n" + "=" * 80)
        print("Running Calibre-based workflow...")
        print("=" * 80)
        from calibre_workflow import CalibreWorkflow
        workflow = CalibreWorkflow(config)
        workflow.run_full_workflow()
    
    else:
        print("\n" + "=" * 80)
        print("Running Local workflow (no Calibre)...")
        print("=" * 80)
        output_dir = generate_mto_dataset_local(
            config,
            output_dir=args.output,
            samples_per_scenario=args.samples
        )
        
        # Analyze if requested
        if args.analyze:
            analyze_generated_images(output_dir, config)
        
        print("\n" + "=" * 80)
        print("Next Steps:")
        print("=" * 80)
        print(f"1. Review generated images in {output_dir}/")
        print("2. Run dataset builder to add defects and create 4-corner composite:")
        print(f"   python dataset_builder.py \\")
        print(f"     --input {output_dir}/ \\")
        print("     --output mto_final_dataset \\")
        print("     --samples 3")
        print()
        print("3. Defects will include:")
        print("   - Missing patterns (primary)")
        print("   - Bridging, necking, CD variation")
        print("   - Corner rounding, LER")
        print("=" * 80)
    
    return 0


if __name__ == "__main__":
    exit(main())
