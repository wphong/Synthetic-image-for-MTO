#!/usr/bin/env python3
"""
GDS Layout Generator for MTO Inspection

Generates GDSII layout files with realistic patterns matching
the MTO scenarios defined in config.
"""

import os
import numpy as np
from typing import List, Tuple
from config import MTOConfig, MTOScenario

try:
    import gdspy
    GDSPY_AVAILABLE = True
except ImportError:
    GDSPY_AVAILABLE = False
    print("Warning: gdspy not installed. Install with: pip install gdspy")


class GDSPatternGenerator:
    """Generate realistic patterns in GDS format"""
    
    def __init__(self, config: MTOConfig):
        self.config = config
        self.unit = config.workflow.GDS_UNIT
        self.precision = config.workflow.GDS_PRECISION
    
    def _get_layer_number(self, layer_name: str) -> Tuple[int, int]:
        """Get GDS layer number and datatype"""
        layer_map = {
            'POLY': (10, 0),
            'CONT': (15, 0),
            'M1': (20, 0),
            'VIA1': (21, 0),
            'M2': (22, 0),
            'VIA2': (23, 0),
            'M3': (24, 0),
            'VIA3': (25, 0),
            'M4': (26, 0),
            'VIA4': (27, 0),
            'M5': (28, 0),
            'VIA5': (29, 0),
            'M6': (30, 0),
        }
        return layer_map.get(layer_name, (99, 0))
    
    def generate_metal_pattern(self, cell, layer_name: str, shot_size_um: float):
        """Generate metal layer pattern (M1, M2, M3, ...)"""
        layer_num, datatype = self._get_layer_number(layer_name)
        metal_num = int(layer_name[1]) if layer_name.startswith('M') else 1
        
        if metal_num <= 2:
            # Fine pitch metal (M1, M2)
            pitch_h = np.random.uniform(0.040, 0.060)  # 40-60 nm
            width_h = pitch_h * 0.4
            pitch_v = np.random.uniform(0.040, 0.060)
            width_v = pitch_v * 0.4
            
            # Horizontal lines
            y = 0
            while y < shot_size_um:
                rect = gdspy.Rectangle(
                    (0, y), (shot_size_um, y + width_h),
                    layer=layer_num, datatype=datatype
                )
                cell.add(rect)
                y += pitch_h
            
            # Vertical lines
            x = 0
            while x < shot_size_um:
                rect = gdspy.Rectangle(
                    (x, 0), (x + width_v, shot_size_um),
                    layer=layer_num, datatype=datatype
                )
                cell.add(rect)
                x += pitch_v
        
        else:
            # Coarser pitch metal (M3+)
            pitch = np.random.uniform(0.080, 0.120)  # 80-120 nm
            width = pitch * 0.5
            
            if metal_num % 2 == 1:  # Odd: horizontal
                y = 0
                while y < shot_size_um:
                    rect = gdspy.Rectangle(
                        (0, y), (shot_size_um, y + width),
                        layer=layer_num, datatype=datatype
                    )
                    cell.add(rect)
                    y += pitch
            else:  # Even: vertical
                x = 0
                while x < shot_size_um:
                    rect = gdspy.Rectangle(
                        (x, 0), (x + width, shot_size_um),
                        layer=layer_num, datatype=datatype
                    )
                    cell.add(rect)
                    x += pitch
    
    def generate_via_pattern(self, cell, layer_name: str, shot_size_um: float):
        """Generate via layer pattern (VIA1, VIA2, ...)"""
        layer_num, datatype = self._get_layer_number(layer_name)
        
        # Via parameters
        via_size = np.random.uniform(0.020, 0.030)  # 20-30 nm
        pitch = np.random.uniform(0.060, 0.100)  # 60-100 nm
        fill_rate = 0.6
        
        # Grid of vias
        y = 0
        while y < shot_size_um:
            x = 0
            while x < shot_size_um:
                if np.random.random() < fill_rate:
                    rect = gdspy.Rectangle(
                        (x, y), (x + via_size, y + via_size),
                        layer=layer_num, datatype=datatype
                    )
                    cell.add(rect)
                    
                    # Sometimes add via array (2x2)
                    if np.random.random() < 0.2:
                        via_pitch = via_size * 2
                        for vx in range(1, 2):
                            for vy in range(1, 2):
                                rect = gdspy.Rectangle(
                                    (x + vx * via_pitch, y + vy * via_pitch),
                                    (x + vx * via_pitch + via_size, y + vy * via_pitch + via_size),
                                    layer=layer_num, datatype=datatype
                                )
                                cell.add(rect)
                
                x += pitch
            y += pitch
    
    def generate_poly_pattern(self, cell, shot_size_um: float):
        """Generate poly gate pattern"""
        layer_num, datatype = self._get_layer_number('POLY')
        
        # Very fine vertical lines
        pitch = np.random.uniform(0.030, 0.050)  # 30-50 nm
        width = pitch * 0.4
        
        x = 0
        while x < shot_size_um:
            rect = gdspy.Rectangle(
                (x, 0), (x + width, shot_size_um),
                layer=layer_num, datatype=datatype
            )
            cell.add(rect)
            x += pitch
    
    def generate_contact_pattern(self, cell, shot_size_um: float):
        """Generate contact pattern"""
        layer_num, datatype = self._get_layer_number('CONT')
        
        # Dense contact array
        contact_size = np.random.uniform(0.025, 0.035)  # 25-35 nm
        pitch = np.random.uniform(0.060, 0.080)  # 60-80 nm
        
        y = 0
        while y < shot_size_um:
            x = 0
            while x < shot_size_um:
                if np.random.random() < 0.5:
                    rect = gdspy.Rectangle(
                        (x, y), (x + contact_size, y + contact_size),
                        layer=layer_num, datatype=datatype
                    )
                    cell.add(rect)
                x += pitch
            y += pitch
    
    def generate_gds_for_scenario(self, scenario: MTOScenario, output_dir: str) -> str:
        """
        Generate GDS file for a single MTO scenario
        
        Returns:
            Path to generated GDS file
        """
        if not GDSPY_AVAILABLE:
            raise ImportError("gdspy is required for GDS generation. Install with: pip install gdspy")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Create library
        lib = gdspy.GdsLibrary(unit=self.unit, precision=self.precision)
        
        # Create cell
        cell = lib.new_cell(scenario.name)
        
        shot_size_um = self.config.physical.SHOT_SIZE_UM
        
        # Generate patterns for each layer
        for layer_name in scenario.layers:
            if layer_name.startswith('M'):
                self.generate_metal_pattern(cell, layer_name, shot_size_um)
            elif layer_name.startswith('VIA'):
                self.generate_via_pattern(cell, layer_name, shot_size_um)
            elif layer_name == 'POLY':
                self.generate_poly_pattern(cell, shot_size_um)
            elif layer_name == 'CONT':
                self.generate_contact_pattern(cell, shot_size_um)
        
        # Save GDS file
        gds_path = os.path.join(output_dir, f"{scenario.name}.gds")
        lib.write_gds(gds_path)
        
        return gds_path


class GDSGenerator:
    """Main GDS generator"""
    
    def __init__(self, config: MTOConfig):
        self.config = config
        self.pattern_gen = GDSPatternGenerator(config)
    
    def generate_all_gds_files(self, output_dir: str = None) -> List[str]:
        """Generate GDS files for all scenarios"""
        if output_dir is None:
            output_dir = self.config.workflow.OUTPUT_DIR_GDS
        
        if not GDSPY_AVAILABLE:
            print("Error: gdspy not installed!")
            print("Install with: pip install gdspy")
            return []
        
        os.makedirs(output_dir, exist_ok=True)
        
        gds_files = []
        
        print(f"\nGenerating GDS files for {len(self.config.scenarios.SCENARIOS)} scenarios...")
        print(f"Output directory: {output_dir}")
        print(f"Shot size: {self.config.physical.SHOT_SIZE_UM} um x {self.config.physical.SHOT_SIZE_UM} um")
        print()
        
        for i, scenario in enumerate(self.config.scenarios.SCENARIOS, 1):
            try:
                gds_path = self.pattern_gen.generate_gds_for_scenario(scenario, output_dir)
                gds_files.append(gds_path)
                layers_str = '+'.join(scenario.layers)
                print(f"  ✓ [{i:2d}/{len(self.config.scenarios.SCENARIOS)}] {scenario.name:20s} ({layers_str})")
            except Exception as e:
                print(f"  ✗ [{i:2d}/{len(self.config.scenarios.SCENARIOS)}] {scenario.name:20s} - Error: {e}")
        
        print(f"\n✓ Generated {len(gds_files)} GDS files")
        return gds_files


def main():
    """Generate all GDS files"""
    from config import MTOConfig
    
    config = MTOConfig()
    
    print("=" * 80)
    print("GDS Layout Generator for MTO Inspection")
    print("=" * 80)
    
    if not GDSPY_AVAILABLE:
        print("\nError: gdspy is not installed!")
        print("\nInstall with:")
        print("  pip install gdspy")
        print("\nAlternatively, use local mode (no Calibre):")
        print("  python mto_realistic_generator.py")
        return
    
    generator = GDSGenerator(config)
    gds_files = generator.generate_all_gds_files()
    
    print("\n" + "=" * 80)
    print("GDS files generated successfully!")
    print("=" * 80)
    print(f"\nLocation: {config.workflow.OUTPUT_DIR_GDS}/")
    print(f"Files: {len(gds_files)}")
    print("\nNext steps:")
    print("  1. Run Calibre DRC: python calibre_workflow.py")
    print("=" * 80)


if __name__ == "__main__":
    main()
