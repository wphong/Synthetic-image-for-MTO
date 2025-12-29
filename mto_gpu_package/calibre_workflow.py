#!/usr/bin/env python3
"""
Calibre Workflow for MTO Inspection

Complete workflow:
1. Generate SVRF files
2. Generate GDS layouts
3. Run Calibre DRC
4. Extract images from Calibre viewer
"""

import os
import subprocess
import glob
from typing import List, Dict
from config import MTOConfig


class CalibreWorkflow:
    """Calibre-based MTO inspection workflow"""
    
    def __init__(self, config: MTOConfig):
        self.config = config
        
        # Validate Calibre installation
        if not self.check_calibre_installation():
            raise RuntimeError(
                f"Calibre not found at {config.workflow.CALIBRE_PATH}\n"
                "Please install Calibre or update CALIBRE_PATH in config.py"
            )
    
    def check_calibre_installation(self) -> bool:
        """Check if Calibre is installed"""
        calibre_path = self.config.workflow.CALIBRE_PATH
        if not os.path.exists(calibre_path):
            return False
        
        # Check for calibre executable
        calibre_cmd = os.path.join(calibre_path, self.config.workflow.CALIBRE_DRC_CMD)
        return os.path.exists(calibre_cmd)
    
    def run_calibre_drc(self, svrf_file: str, runset_dir: str) -> Dict[str, str]:
        """
        Run Calibre DRC for a single SVRF file
        
        Returns:
            Dictionary with result file paths
        """
        scenario_name = os.path.splitext(os.path.basename(svrf_file))[0]
        
        # Create runset directory
        os.makedirs(runset_dir, exist_ok=True)
        
        # Calibre command
        calibre_cmd = os.path.join(
            self.config.workflow.CALIBRE_PATH,
            self.config.workflow.CALIBRE_DRC_CMD
        )
        
        # Run Calibre
        cmd = [
            calibre_cmd,
            '-drc',
            '-hier',
            '-turbo',
            svrf_file
        ]
        
        try:
            print(f"  Running Calibre DRC for {scenario_name}...")
            result = subprocess.run(
                cmd,
                cwd=runset_dir,
                capture_output=True,
                text=True,
                timeout=300  # 5 minute timeout
            )
            
            if result.returncode != 0:
                print(f"  ⚠️  Calibre returned errors (this is expected for pattern checking)")
                # Don't fail - DRC errors are expected for defect patterns
            
            # Collect result files
            results = {
                'db': os.path.join(runset_dir, f"{scenario_name}_drc.db"),
                'report': os.path.join(runset_dir, f"{scenario_name}_summary.rpt"),
                'checkmap': os.path.join(runset_dir, f"{scenario_name}_checkmap.map"),
            }
            
            return results
        
        except subprocess.TimeoutExpired:
            print(f"  ✗ Timeout running Calibre for {scenario_name}")
            return {}
        except Exception as e:
            print(f"  ✗ Error running Calibre for {scenario_name}: {e}")
            return {}
    
    def extract_image_from_calibre(self, gds_file: str, output_image: str) -> bool:
        """
        Extract PNG image from GDS using Calibre viewer
        
        Note: This requires Calibre viewer and may need manual setup
        for automated screenshot capture. Alternative: use KLayout.
        """
        # This is a placeholder - actual implementation depends on
        # Calibre viewer automation capabilities
        
        print(f"  ⚠️  Image extraction from Calibre viewer requires manual setup")
        print(f"     Alternative: Use KLayout for automated image generation")
        print(f"     Or use local mode (no Calibre) for direct image generation")
        
        return False
    
    def run_full_workflow(self):
        """Run complete Calibre-based workflow"""
        print("=" * 80)
        print("Calibre-based MTO Inspection Workflow")
        print("=" * 80)
        print()
        
        # Step 1: Generate SVRF files
        print("Step 1/4: Generating SVRF files...")
        from svrf_generator import SVRFGenerator
        
        svrf_gen = SVRFGenerator(self.config)
        svrf_files = svrf_gen.generate_all_svrf_files()
        print(f"  ✓ Generated {len(svrf_files)} SVRF files\n")
        
        # Step 2: Generate GDS files
        print("Step 2/4: Generating GDS layouts...")
        from gds_generator import GDSGenerator
        
        gds_gen = GDSGenerator(self.config)
        gds_files = gds_gen.generate_all_gds_files()
        print(f"  ✓ Generated {len(gds_files)} GDS files\n")
        
        # Step 3: Run Calibre DRC
        print("Step 3/4: Running Calibre DRC...")
        results_dir = self.config.workflow.OUTPUT_DIR_CALIBRE_RESULTS
        os.makedirs(results_dir, exist_ok=True)
        
        all_results = []
        for svrf_file in svrf_files:
            result = self.run_calibre_drc(svrf_file, results_dir)
            all_results.append(result)
        
        print(f"  ✓ Completed Calibre DRC runs\n")
        
        # Step 4: Extract images
        print("Step 4/4: Extracting images...")
        print("  ⚠️  Image extraction requires additional setup")
        print("  Options:")
        print("    A) Use KLayout for automated image export")
        print("    B) Use local mode (no Calibre) for direct generation")
        print("    C) Manually export from Calibre viewer")
        print()
        
        # Summary
        print("=" * 80)
        print("Workflow Summary")
        print("=" * 80)
        print(f"  SVRF files:     {len(svrf_files)} in {self.config.workflow.OUTPUT_DIR_SVRF}/")
        print(f"  GDS files:      {len(gds_files)} in {self.config.workflow.OUTPUT_DIR_GDS}/")
        print(f"  Calibre results: {len(all_results)} in {results_dir}/")
        print()
        print("⚠️  Note: For automated image generation, consider using local mode:")
        print("   python mto_realistic_generator.py --mode local")
        print("=" * 80)


def main():
    """Run Calibre workflow"""
    from config import MTOConfig
    
    config = MTOConfig()
    
    # Check if Calibre mode is enabled
    if not config.workflow.USE_CALIBRE:
        print("=" * 80)
        print("Calibre Mode Not Enabled")
        print("=" * 80)
        print()
        print("To use Calibre-based workflow, set USE_CALIBRE=True in config.py")
        print()
        print("Or use local mode instead:")
        print("  python mto_realistic_generator.py --mode local")
        print()
        return
    
    try:
        workflow = CalibreWorkflow(config)
        workflow.run_full_workflow()
    except RuntimeError as e:
        print(f"\nError: {e}")
        print("\nAlternatives:")
        print("  1. Install Calibre and update CALIBRE_PATH in config.py")
        print("  2. Use local mode: python mto_realistic_generator.py --mode local")


if __name__ == "__main__":
    main()
