#!/usr/bin/env python3
"""
MTO-Realistic Pattern Generator - Central Configuration

Supports two modes:
1. Calibre-based: SVRF → GDS → Calibre → Image extraction
2. Local mode: Direct numpy/cv2 image generation (no Calibre)
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class PhysicalConfig:
    """Physical parameters of the die and shots"""
    
    # Die dimensions (um)
    DIE_WIDTH_UM: float = 103312.0
    DIE_HEIGHT_UM: float = 131318.0
    EDGE_OFFSET_UM: float = 720.0
    
    # Shot parameters (um)
    SHOT_SIZE_UM: float = 720.0  # 720 um x 720 um per corner
    
    # Resolution (um/pixel) - CONFIGURABLE
    PIXEL_SIZE_UM: float = 0.2  # Default: 0.2 um/pixel
    # Options: 0.05 (high), 0.1 (medium), 0.2 (low), 0.5 (very low)
    
    # 4-corner shot coordinates (um)
    # Format: (X, Y) with edge offset already included
    CORNER_COORDS: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'TL': (24163 + 720, 141478 + 720),  # Top-Left
        'TR': (127475 + 720, 141478 + 720), # Top-Right
        'BR': (121475 + 720, 10160 + 720),  # Bottom-Right (C in original)
        'BL': (24163 + 720, 10160 + 720),   # Bottom-Left (D in original)
    })
    
    @property
    def shot_size_pixels(self) -> int:
        """Calculate shot size in pixels based on resolution"""
        return int(self.SHOT_SIZE_UM / self.PIXEL_SIZE_UM)
    
    @property
    def composite_white_spacing(self) -> int:
        """White spacing between corner shots in composite image"""
        return 20  # pixels
    
    @property
    def composite_size_pixels(self) -> int:
        """Total composite image size (4 corners + spacing)"""
        shot_px = self.shot_size_pixels
        spacing = self.composite_white_spacing
        return (shot_px * 2) + (spacing * 3)
    
    def get_resolution_info(self) -> str:
        """Get human-readable resolution info"""
        return f"""
Resolution Configuration:
  Pixel size:        {self.PIXEL_SIZE_UM} um/pixel
  Shot size:         {self.SHOT_SIZE_UM} um x {self.SHOT_SIZE_UM} um
  Image size:        {self.shot_size_pixels} x {self.shot_size_pixels} pixels
  Single shot:       ~{(self.shot_size_pixels**2 * 3 / 1024**2):.1f} MB (RGB)
  Composite (4-corner): {self.composite_size_pixels} x {self.composite_size_pixels} pixels
  Composite size:    ~{(self.composite_size_pixels**2 * 3 / 1024**2):.1f} MB (RGB)
"""


@dataclass
class CalibreColors:
    """Calibre viewer standard color scheme (RGB)"""
    
    COLORS: Dict[str, Tuple[int, int, int]] = field(default_factory=lambda: {
        'M1': (255, 0, 0),      # Red
        'M2': (0, 255, 0),      # Green
        'M3': (0, 0, 255),      # Blue
        'M4': (255, 255, 0),    # Yellow
        'M5': (255, 0, 255),    # Magenta
        'M6': (0, 255, 255),    # Cyan
        'M7': (255, 128, 0),    # Orange
        'VIA1': (0, 255, 255),  # Cyan
        'VIA2': (255, 255, 255),# White
        'VIA3': (0, 255, 255),  # Cyan
        'VIA4': (255, 255, 255),# White
        'VIA5': (0, 255, 255),  # Cyan
        'POLY': (255, 0, 255),  # Magenta
        'CONT': (255, 128, 0),  # Orange
    })
    
    def get_color(self, layer_name: str) -> Tuple[int, int, int]:
        """Get color for layer, default to white if not found"""
        return self.COLORS.get(layer_name, (255, 255, 255))


@dataclass  
class MTOScenario:
    """Single MTO inspection scenario"""
    name: str
    layers: List[str]
    description: str


class MTOScenarios:
    """MTO shot scenarios matching real foundry workflow"""
    
    SCENARIOS: List[MTOScenario] = [
        # Metal layer only shots
        MTOScenario('M1_MTO', ['M1'], 'M1 metal layer inspection'),
        MTOScenario('M2_MTO', ['M2'], 'M2 metal layer inspection'),
        MTOScenario('M3_MTO', ['M3'], 'M3 metal layer inspection'),
        MTOScenario('M4_MTO', ['M4'], 'M4 metal layer inspection'),
        MTOScenario('M5_MTO', ['M5'], 'M5 metal layer inspection'),
        
        # Via stack shots (metal-via-metal)
        MTOScenario('VIA1_MTO', ['M1', 'VIA1'], 'VIA1 with M1 landing'),
        MTOScenario('VIA1_STACK', ['M1', 'VIA1', 'M2'], 'VIA1 full stack'),
        MTOScenario('VIA2_MTO', ['M2', 'VIA2'], 'VIA2 with M2 landing'),
        MTOScenario('VIA2_STACK', ['M2', 'VIA2', 'M3'], 'VIA2 full stack'),
        MTOScenario('VIA3_MTO', ['M3', 'VIA3'], 'VIA3 with M3 landing'),
        MTOScenario('VIA3_STACK', ['M3', 'VIA3', 'M4'], 'VIA3 full stack'),
        MTOScenario('VIA4_MTO', ['M4', 'VIA4'], 'VIA4 with M4 landing'),
        
        # Lower level shots
        MTOScenario('POLY_MTO', ['POLY'], 'Poly gate inspection'),
        MTOScenario('CONT_MTO', ['POLY', 'CONT'], 'Contact inspection'),
    ]
    
    @classmethod
    def get_scenario_by_name(cls, name: str) -> MTOScenario:
        """Get scenario by name"""
        for scenario in cls.SCENARIOS:
            if scenario.name == name:
                return scenario
        raise ValueError(f"Scenario '{name}' not found")
    
    @classmethod
    def get_scenarios_by_layer(cls, layer: str) -> List[MTOScenario]:
        """Get all scenarios containing a specific layer"""
        return [s for s in cls.SCENARIOS if layer in s.layers]


@dataclass
class WorkflowConfig:
    """Workflow mode configuration"""
    
    # Mode selection
    USE_CALIBRE: bool = False  # True: Calibre-based, False: Local mode
    
    # GPU acceleration settings
    USE_GPU: bool = True  # Enable GPU acceleration (requires PyTorch with CUDA)
    GPU_DEVICE: str = "cuda:0"  # GPU device (cuda:0, cuda:1, etc.)
    BATCH_SIZE: int = 4  # Number of images to process simultaneously on GPU
    
    # Calibre paths (only needed if USE_CALIBRE=True)
    CALIBRE_PATH: str = "/tools/mentor/calibre/bin"  # Adjust for your system
    CALIBRE_DRC_CMD: str = "calibre"
    CALIBRE_VIEW_CMD: str = "calibredrv"
    
    # GDS parameters (only needed if USE_CALIBRE=True)
    GDS_UNIT: float = 1e-9  # 1 nm = 1e-9 m
    GDS_PRECISION: float = 1e-12  # 1 pm = 1e-12 m
    
    # Output directories
    OUTPUT_DIR_PATTERNS: str = "mto_patterns"
    OUTPUT_DIR_GDS: str = "mto_gds"
    OUTPUT_DIR_SVRF: str = "mto_svrf"
    OUTPUT_DIR_CALIBRE_RESULTS: str = "mto_calibre_results"
    OUTPUT_DIR_DATASET: str = "mto_final_dataset"
    
    def get_workflow_description(self) -> str:
        """Get description of current workflow"""
        if self.USE_CALIBRE:
            return """
Workflow Mode: Calibre-based
  1. Generate SVRF files (DRC rules)
  2. Generate GDS layouts
  3. Run Calibre DRC
  4. Extract images from Calibre viewer
  
Requirements:
  - Calibre installed at: {self.CALIBRE_PATH}
  - gdspy or gdstk library
"""
        else:
            return """
Workflow Mode: Local (no Calibre)
  1. Generate patterns directly with numpy/cv2
  2. Apply Calibre color scheme
  3. Export as PNG images
  
Requirements:
  - numpy, opencv-python
"""


@dataclass
class DatasetConfig:
    """Dataset generation parameters"""
    
    # Dataset split ratios
    TRAIN_RATIO: float = 0.7
    VAL_RATIO: float = 0.15
    TEST_RATIO: float = 0.15
    
    # Samples per scenario
    SAMPLES_PER_SCENARIO: int = 5
    DEFECT_SAMPLES_PER_CLEAN: int = 3  # Defect variations per clean image
    
    # Defect generation
    DEFECT_TYPES: List[str] = field(default_factory=lambda: [
        'missing_pattern',
        'random_missing',
        'partial_missing',
        'clustered_missing',
        'bridging',
        'necking',
        'cd_variation',
        'corner_rounding',
        'line_edge_roughness'
    ])
    
    # Severity levels
    SEVERITY_LEVELS: Dict[str, str] = field(default_factory=lambda: {
        'critical': 'Critical defects (kills die)',
        'major': 'Major defects (yield impact)',
        'minor': 'Minor defects (monitoring)'
    })
    
    # Random seed for reproducibility
    RANDOM_SEED: int = 42


class MTOConfig:
    """
    Central configuration for MTO-Realistic Pattern Generator
    
    Usage:
        config = MTOConfig()
        
        # Change resolution
        config.physical.PIXEL_SIZE_UM = 0.1  # Higher resolution
        
        # Use Calibre workflow
        config.workflow.USE_CALIBRE = True
        
        # Change samples
        config.dataset.SAMPLES_PER_SCENARIO = 10
    """
    
    def __init__(self):
        self.physical = PhysicalConfig()
        self.colors = CalibreColors()
        self.scenarios = MTOScenarios()
        self.workflow = WorkflowConfig()
        self.dataset = DatasetConfig()
    
    def print_summary(self):
        """Print configuration summary"""
        print("=" * 80)
        print("MTO-Realistic Pattern Generator - Configuration Summary")
        print("=" * 80)
        
        print("\n📐 Physical Configuration")
        print("-" * 80)
        print(f"  Die size:          {self.physical.DIE_WIDTH_UM/1000:.1f} mm x {self.physical.DIE_HEIGHT_UM/1000:.1f} mm")
        print(f"  Shot size:         {self.physical.SHOT_SIZE_UM} um x {self.physical.SHOT_SIZE_UM} um")
        print(f"  Resolution:        {self.physical.PIXEL_SIZE_UM} um/pixel")
        print(f"  Shot pixels:       {self.physical.shot_size_pixels} x {self.physical.shot_size_pixels}")
        print(f"  Composite pixels:  {self.physical.composite_size_pixels} x {self.physical.composite_size_pixels}")
        print(f"  Memory per shot:   ~{(self.physical.shot_size_pixels**2 * 3 / 1024**2):.1f} MB")
        print(f"  Memory composite:  ~{(self.physical.composite_size_pixels**2 * 3 / 1024**2):.1f} MB")
        
        print("\n🔧 Workflow Configuration")
        print("-" * 80)
        print(f"  Mode:              {'Calibre-based' if self.workflow.USE_CALIBRE else 'Local (no Calibre)'}")
        if self.workflow.USE_CALIBRE:
            print(f"  Calibre path:      {self.workflow.CALIBRE_PATH}")
        
        print("\n📊 Dataset Configuration")
        print("-" * 80)
        print(f"  Scenarios:         {len(self.scenarios.SCENARIOS)}")
        print(f"  Samples/scenario:  {self.dataset.SAMPLES_PER_SCENARIO}")
        print(f"  Defects/sample:    {self.dataset.DEFECT_SAMPLES_PER_CLEAN}")
        print(f"  Total images:      {len(self.scenarios.SCENARIOS) * self.dataset.SAMPLES_PER_SCENARIO * (1 + self.dataset.DEFECT_SAMPLES_PER_CLEAN) * 4} (with 4-corners)")
        print(f"  Train/Val/Test:    {self.dataset.TRAIN_RATIO}/{self.dataset.VAL_RATIO}/{self.dataset.TEST_RATIO}")
        
        print("\n🎨 Layer Colors (Calibre Standard)")
        print("-" * 80)
        for layer, color in list(self.colors.COLORS.items())[:8]:  # Show first 8
            print(f"  {layer:8s} = RGB{color}")
        print(f"  ... and {len(self.colors.COLORS) - 8} more layers")
        
        print("\n📋 MTO Scenarios")
        print("-" * 80)
        for i, scenario in enumerate(self.scenarios.SCENARIOS[:5], 1):
            layers_str = ' + '.join(scenario.layers)
            print(f"  {i}. {scenario.name:20s} ({layers_str})")
        print(f"  ... and {len(self.scenarios.SCENARIOS) - 5} more scenarios")
        
        print("\n" + "=" * 80)
    
    def validate(self):
        """Validate configuration"""
        errors = []
        
        # Check resolution
        if self.physical.PIXEL_SIZE_UM <= 0:
            errors.append("PIXEL_SIZE_UM must be positive")
        
        # Check shot size
        if self.physical.SHOT_SIZE_UM <= 0:
            errors.append("SHOT_SIZE_UM must be positive")
        
        # Check dataset ratios
        total_ratio = self.dataset.TRAIN_RATIO + self.dataset.VAL_RATIO + self.dataset.TEST_RATIO
        if abs(total_ratio - 1.0) > 0.01:
            errors.append(f"Dataset ratios must sum to 1.0 (got {total_ratio})")
        
        # Check Calibre path if Calibre mode
        if self.workflow.USE_CALIBRE:
            if not os.path.exists(self.workflow.CALIBRE_PATH):
                errors.append(f"Calibre path not found: {self.workflow.CALIBRE_PATH}")
        
        if errors:
            raise ValueError("Configuration validation failed:\n  - " + "\n  - ".join(errors))
        
        return True


# Create default global config instance
default_config = MTOConfig()


if __name__ == "__main__":
    # Example usage
    config = MTOConfig()
    
    # Print default configuration
    config.print_summary()
    
    print("\n" + "=" * 80)
    print("Resolution Examples:")
    print("=" * 80)
    
    for resolution in [0.05, 0.1, 0.2, 0.5]:
        config.physical.PIXEL_SIZE_UM = resolution
        print(f"\nResolution: {resolution} um/pixel")
        print(f"  Shot size:     {config.physical.shot_size_pixels} x {config.physical.shot_size_pixels} pixels")
        print(f"  Memory:        ~{(config.physical.shot_size_pixels**2 * 3 / 1024**2):.1f} MB per shot")
        print(f"  Composite:     {config.physical.composite_size_pixels} x {config.physical.composite_size_pixels} pixels")
    
    # Validate
    config.physical.PIXEL_SIZE_UM = 0.2  # Reset to default
    config.validate()
    print("\n✅ Configuration validated successfully!")
