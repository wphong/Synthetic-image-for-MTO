#!/usr/bin/env python3
"""
Deformation Engine for MTO 4-Corner Synthetic Data

This module implements physics-based pattern deformations to simulate
real semiconductor fabrication defects for ML training.

Focus areas:
- Pattern deformation (corner rounding, LER, CD variation)
- Process defects (bridging, necking, collapse)
- Overlay errors
"""

import numpy as np
import cv2
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import random


class DefectSeverity(Enum):
    """Defect severity levels"""
    CRITICAL = "critical"  # Immediate failure
    MAJOR = "major"        # Reliability issue
    MINOR = "minor"        # Marginal/cosmetic
    NORMAL = "normal"      # No defect


@dataclass
class DefectConfig:
    """Configuration for defect generation"""
    severity: DefectSeverity
    defect_types: List[str]
    probability: float = 1.0


class LithoDeformation:
    """
    Lithography-induced pattern deformations
    Simulates effects from photolithography process
    """
    
    @staticmethod
    def corner_rounding(image: np.ndarray, radius_range: Tuple[int, int] = (2, 5),
                       smoothness: int = 2) -> np.ndarray:
        """
        Corner rounding due to OPC insufficiency or dose problems
        
        Physical cause:
        - Under-exposure leads to round corners
        - Insufficient OPC correction
        - Resist diffusion effects
        
        Args:
            image: Binary or grayscale image
            radius_range: Range of corner radius (pixels)
            smoothness: Number of passes (1-5), higher = smoother
        
        Returns:
            Deformed image with rounded corners
        """
        result = image.copy()
        radius = np.random.randint(*radius_range)
        
        # Multi-pass morphological closing for smoother corners
        for i in range(smoothness):
            kernel_size = max(3, radius * 2 + 1 - i * 2)
            if kernel_size < 3:
                break
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (kernel_size, kernel_size)
            )
            result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        return result
    
    @staticmethod
    def line_edge_roughness(image: np.ndarray, sigma: float = 1.0,
                           amplitude: float = 2.0) -> np.ndarray:
        """
        Line Edge Roughness (LER) - photoresist/etch variation
        
        Physical cause:
        - Photoresist molecular size variation
        - Etch rate non-uniformity
        - Plasma damage at edges
        
        Args:
            image: Binary image
            sigma: Smoothness of roughness (lower = more rough)
            amplitude: Magnitude of edge displacement
        
        Returns:
            Image with rough edges
        """
        # Find edges
        edges = cv2.Canny(image, 50, 150)
        
        # Generate smooth random noise for edge displacement
        h, w = image.shape[:2]
        noise = np.random.randn(h, w) * amplitude
        noise = cv2.GaussianBlur(noise.astype(np.float32), (5, 5), sigma)
        
        # Apply displacement to edges
        result = image.copy()
        edge_coords = np.where(edges > 0)
        
        for y, x in zip(*edge_coords):
            # Random displacement along edge normal
            displacement = int(noise[y, x])
            
            # Apply displacement (simple version)
            if 0 <= y + displacement < h and 0 <= x + displacement < w:
                if image[y, x] > 0:  # White pixel
                    # Erode slightly
                    for dy in range(-abs(displacement), abs(displacement)+1):
                        for dx in range(-abs(displacement), abs(displacement)+1):
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < h and 0 <= nx < w:
                                if displacement < 0:
                                    result[ny, nx] = 0
        
        return result
    
    @staticmethod
    def cd_variation(image: np.ndarray, variation_percent: float = 10,
                    mode: str = 'random') -> np.ndarray:
        """
        Critical Dimension (CD) variation
        
        Physical cause:
        - Dose non-uniformity across wafer
        - Focus variation
        - Temperature gradients during exposure
        
        Args:
            image: Binary image
            variation_percent: Percentage of CD variation (0-30)
            mode: 'random', 'global_over', 'global_under', 'local'
        
        Returns:
            Image with CD variation applied
        """
        if mode == 'random':
            mode = random.choice(['global_over', 'global_under', 'local'])
        
        if mode == 'global_over':
            # Over-exposure: lines become thicker (dilation)
            kernel_size = int(2 * variation_percent / 10) + 1
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            return cv2.dilate(image, kernel, iterations=1)
        
        elif mode == 'global_under':
            # Under-exposure: lines become thinner (erosion)
            kernel_size = int(2 * variation_percent / 10) + 1
            kernel = np.ones((kernel_size, kernel_size), np.uint8)
            return cv2.erode(image, kernel, iterations=1)
        
        elif mode == 'local':
            # Local variation: different areas have different CD
            result = image.copy()
            h, w = image.shape[:2]
            
            # Divide into regions and apply different variations
            regions = 4
            region_h = h // regions
            region_w = w // regions
            
            for i in range(regions):
                for j in range(regions):
                    y1, y2 = i * region_h, (i+1) * region_h
                    x1, x2 = j * region_w, (j+1) * region_w
                    
                    # Random variation for this region
                    local_var = np.random.uniform(-variation_percent/2, variation_percent/2)
                    kernel_size = max(1, int(abs(local_var) / 5)) * 2 + 1
                    kernel = np.ones((kernel_size, kernel_size), np.uint8)
                    
                    region = result[y1:y2, x1:x2]
                    if local_var > 0:
                        result[y1:y2, x1:x2] = cv2.dilate(region, kernel, iterations=1)
                    else:
                        result[y1:y2, x1:x2] = cv2.erode(region, kernel, iterations=1)
            
            return result
        
        return image


class ProcessDefects:
    """
    Process-induced defects during fabrication
    """
    
    @staticmethod
    def find_close_features(image: np.ndarray, max_distance: int = 10) -> List[Dict]:
        """Find features that are close together (candidates for bridging)"""
        # Find contours
        contours, _ = cv2.findContours(
            image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        close_pairs = []
        
        # Check each pair of contours
        for i in range(len(contours)):
            for j in range(i+1, len(contours)):
                # Calculate minimum distance between contours
                min_dist = float('inf')
                closest_pts = None
                
                for pt1 in contours[i]:
                    for pt2 in contours[j]:
                        dist = np.linalg.norm(pt1[0] - pt2[0])
                        if dist < min_dist:
                            min_dist = dist
                            closest_pts = (tuple(pt1[0]), tuple(pt2[0]))
                
                if min_dist < max_distance:
                    close_pairs.append({
                        'distance': min_dist,
                        'points': closest_pts,
                        'contours': (i, j)
                    })
        
        return close_pairs
    
    @staticmethod
    def bridging(image: np.ndarray, threshold_distance: int = 8,
                probability: float = 0.3) -> Tuple[np.ndarray, List]:
        """
        Bridging - adjacent features connect unintentionally
        
        Physical causes:
        - Over-exposure
        - Over-development
        - Particle contamination between lines
        
        Args:
            image: Binary image
            threshold_distance: Maximum distance for bridging
            probability: Probability of bridging for each close pair
        
        Returns:
            Tuple of (deformed image, list of bridge locations)
        """
        result = image.copy()
        bridges = []
        
        # Find close feature pairs
        close_pairs = ProcessDefects.find_close_features(image, threshold_distance)
        
        for pair in close_pairs:
            if random.random() < probability:
                pt1, pt2 = pair['points']
                
                # Draw bridge between points
                thickness = np.random.randint(1, 4)
                cv2.line(result, pt1, pt2, 255, thickness)
                
                bridges.append({
                    'from': pt1,
                    'to': pt2,
                    'thickness': thickness
                })
        
        return result, bridges
    
    @staticmethod
    def necking(image: np.ndarray, severity: str = 'medium') -> np.ndarray:
        """
        Necking - local thinning of lines
        
        Physical causes:
        - Under-exposure at narrow sections
        - Standing wave effects in resist
        - Resist thickness variation
        
        Args:
            image: Binary image
            severity: 'mild', 'medium', 'severe'
        
        Returns:
            Image with necking applied
        """
        severity_params = {
            'mild': {'iterations': 1, 'kernel': 3, 'prob': 0.3},
            'medium': {'iterations': 2, 'kernel': 3, 'prob': 0.5},
            'severe': {'iterations': 3, 'kernel': 5, 'prob': 0.7}
        }
        
        params = severity_params.get(severity, severity_params['medium'])
        
        result = image.copy()
        
        # Find contours to identify line segments
        contours, _ = cv2.findContours(
            image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Apply local erosion at random points along contours
        kernel = np.ones((params['kernel'], params['kernel']), np.uint8)
        
        for contour in contours:
            # Sample points along the contour
            num_points = len(contour)
            sample_indices = np.random.choice(
                num_points, 
                size=max(1, int(num_points * params['prob'])),
                replace=False
            )
            
            for idx in sample_indices:
                y, x = contour[idx][0][1], contour[idx][0][0]
                
                # Local erosion around this point
                y1, y2 = max(0, y-5), min(result.shape[0], y+5)
                x1, x2 = max(0, x-5), min(result.shape[1], x+5)
                
                region = result[y1:y2, x1:x2]
                if region.size > 0:
                    eroded = cv2.erode(region, kernel, iterations=params['iterations'])
                    result[y1:y2, x1:x2] = eroded
        
        return result
    
    @staticmethod
    def pattern_collapse(image: np.ndarray, aspect_ratio_threshold: float = 5.0,
                        collapse_probability: float = 0.2) -> Tuple[np.ndarray, List]:
        """
        Pattern collapse - high aspect ratio structures fail
        
        Physical causes:
        - Insufficient mechanical strength (high aspect ratio)
        - Capillary forces during drying
        - Pattern density effects
        
        Args:
            image: Binary image
            aspect_ratio_threshold: Minimum aspect ratio for collapse risk
            collapse_probability: Probability of collapse for vulnerable features
        
        Returns:
            Tuple of (deformed image, list of collapsed regions)
        """
        result = image.copy()
        collapsed = []
        
        # Find contours
        contours, _ = cv2.findContours(
            image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        for i, contour in enumerate(contours):
            # Calculate aspect ratio
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            
            if width == 0 or height == 0:
                continue
            
            aspect_ratio = max(width, height) / min(width, height)
            
            if aspect_ratio > aspect_ratio_threshold:
                if random.random() < collapse_probability:
                    # Simulate collapse by severely eroding the contour
                    mask = np.zeros_like(image)
                    cv2.drawContours(mask, [contour], 0, 255, -1)
                    
                    # Heavy erosion to simulate collapse
                    kernel = np.ones((5, 5), np.uint8)
                    collapsed_mask = cv2.erode(mask, kernel, iterations=3)
                    
                    # Remove original and add collapsed version
                    result[mask > 0] = 0
                    result[collapsed_mask > 0] = 255
                    
                    collapsed.append({
                        'contour_idx': i,
                        'aspect_ratio': aspect_ratio,
                        'original_box': rect
                    })
        
        return result, collapsed
    
    @staticmethod
    def missing_pattern(image: np.ndarray, missing_rate: float = 0.1,
                       missing_type: str = 'random') -> Tuple[np.ndarray, List]:
        """
        Missing pattern - features that should exist but don't (MTO primary concern)
        
        Physical causes:
        - Resist not developed properly
        - Etch mask failure
        - Incomplete exposure
        - Process window excursion
        
        Args:
            image: Binary image
            missing_rate: Fraction of features to delete (0.05-0.3)
            missing_type: 'random', 'clustered', 'partial'
        
        Returns:
            Tuple of (image with missing patterns, list of deleted features)
        """
        result = image.copy()
        missing_list = []
        
        # Find all features (contours)
        contours, _ = cv2.findContours(
            image.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) == 0:
            return result, missing_list
        
        if missing_type == 'random':
            # Randomly delete complete features
            num_to_delete = max(1, int(len(contours) * missing_rate))
            delete_indices = random.sample(range(len(contours)), num_to_delete)
            
            for idx in delete_indices:
                contour = contours[idx]
                # Delete entire feature
                cv2.drawContours(result, [contour], 0, 0, -1)
                
                # Record deletion
                M = cv2.moments(contour)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    area = cv2.contourArea(contour)
                    missing_list.append({
                        'center': (cx, cy),
                        'area': area,
                        'type': 'complete_missing'
                    })
        
        elif missing_type == 'partial':
            # Partially delete features (incomplete patterns)
            num_to_affect = max(1, int(len(contours) * missing_rate))
            affect_indices = random.sample(range(len(contours)), num_to_affect)
            
            for idx in affect_indices:
                contour = contours[idx]
                
                # Create mask for this feature
                mask = np.zeros_like(image)
                cv2.drawContours(mask, [contour], 0, 255, -1)
                
                # Erode heavily to create partial deletion
                kernel_size = np.random.randint(5, 15)
                kernel = np.ones((kernel_size, kernel_size), np.uint8)
                eroded = cv2.erode(mask, kernel, iterations=np.random.randint(1, 3))
                
                # Apply partial deletion
                result[mask > 0] = 0
                result[eroded > 0] = 255
                
                M = cv2.moments(contour)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    missing_list.append({
                        'center': (cx, cy),
                        'type': 'partial_missing'
                    })
        
        elif missing_type == 'clustered':
            # Delete features in a localized region (local process failure)
            if len(contours) < 5:
                return ProcessDefects.missing_pattern(image, missing_rate, 'random')
            
            # Pick random center point
            h, w = image.shape
            cluster_x = np.random.randint(w // 4, 3 * w // 4)
            cluster_y = np.random.randint(h // 4, 3 * h // 4)
            cluster_radius = np.random.randint(50, 150)
            
            for contour in contours:
                M = cv2.moments(contour)
                if M['m00'] != 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    
                    # Distance from cluster center
                    dist = np.sqrt((cx - cluster_x)**2 + (cy - cluster_y)**2)
                    
                    if dist < cluster_radius:
                        # Delete this feature
                        cv2.drawContours(result, [contour], 0, 0, -1)
                        missing_list.append({
                            'center': (cx, cy),
                            'type': 'clustered_missing'
                        })
        
        return result, missing_list
    
    @staticmethod
    def micro_bridging(image: np.ndarray, particle_size_range: Tuple[int, int] = (1, 3),
                      defect_density: float = 0.15) -> Tuple[np.ndarray, List]:
        """
        Micro-bridging - small particle-induced bridges
        
        Physical causes:
        - Airborne particles landing between features
        - Resist residue
        - Etch byproducts
        
        Args:
            image: Binary image
            particle_size_range: Range of particle sizes
            defect_density: Fraction of close spacings with defects
        
        Returns:
            Tuple of (deformed image, list of particle locations)
        """
        result = image.copy()
        particles = []
        
        # Find close feature pairs
        close_pairs = ProcessDefects.find_close_features(image, max_distance=15)
        
        for pair in close_pairs:
            if random.random() < defect_density:
                pt1, pt2 = pair['points']
                
                # Place particle between features
                center_x = (pt1[0] + pt2[0]) // 2
                center_y = (pt1[1] + pt2[1]) // 2
                
                particle_size = np.random.randint(*particle_size_range)
                
                # Draw particle
                cv2.circle(result, (center_x, center_y), particle_size, 255, -1)
                
                particles.append({
                    'center': (center_x, center_y),
                    'size': particle_size
                })
        
        return result, particles


class OverlayDefects:
    """
    Layer-to-layer alignment errors
    """
    
    @staticmethod
    def via_misalignment(via_layer: np.ndarray, metal_layer: np.ndarray,
                        shift_range: Tuple[int, int] = (-5, 5)) -> Tuple[np.ndarray, Tuple]:
        """
        Via misalignment with respect to metal landing pad
        
        Args:
            via_layer: Via layer image
            metal_layer: Metal layer image
            shift_range: Range of X/Y shift in pixels
        
        Returns:
            Tuple of (combined image, (shift_x, shift_y))
        """
        shift_x = np.random.randint(*shift_range)
        shift_y = np.random.randint(*shift_range)
        
        # Apply shift to via layer
        h, w = via_layer.shape[:2]
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        shifted_via = cv2.warpAffine(via_layer, M, (w, h))
        
        # Combine layers (OR operation for visibility)
        combined = cv2.bitwise_or(shifted_via, metal_layer)
        
        return combined, (shift_x, shift_y)
    
    @staticmethod
    def rotational_misalignment(layer1: np.ndarray, layer2: np.ndarray,
                               angle_range: Tuple[float, float] = (-0.5, 0.5)) -> Tuple[np.ndarray, float]:
        """
        Rotational misalignment between layers
        
        Args:
            layer1: First layer image
            layer2: Second layer image (will be rotated)
            angle_range: Range of rotation angles in degrees
        
        Returns:
            Tuple of (combined image, rotation angle)
        """
        angle = np.random.uniform(*angle_range)
        
        h, w = layer2.shape[:2]
        center = (w // 2, h // 2)
        
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(layer2, M, (w, h))
        
        # Combine layers
        combined = cv2.bitwise_or(layer1, rotated)
        
        return combined, angle


class DeformationPipeline:
    """
    Complete deformation pipeline with severity control
    """
    
    # Severity distribution matching real foundry statistics
    SEVERITY_DISTRIBUTION = {
        DefectSeverity.CRITICAL: 0.15,
        DefectSeverity.MAJOR: 0.30,
        DefectSeverity.MINOR: 0.35,
        DefectSeverity.NORMAL: 0.20
    }
    
    def __init__(self, seed: Optional[int] = None):
        self.litho = LithoDeformation()
        self.process = ProcessDefects()
        self.overlay = OverlayDefects()
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
    
    def apply_deformation(self, clean_image: np.ndarray,
                         severity: Optional[DefectSeverity] = None) -> Tuple[np.ndarray, Dict]:
        """
        Apply physics-based deformations to clean image
        Supports both RGB (multi-layer) and grayscale images
        
        Args:
            clean_image: Clean pattern image (RGB or grayscale)
            severity: Defect severity (random if None)
        
        Returns:
            Tuple of (deformed image, metadata dict)
        """
        # Check if RGB or grayscale
        is_rgb = len(clean_image.shape) == 3 and clean_image.shape[2] == 3
        
        if is_rgb:
            # For RGB, convert to grayscale for deformation, then reapply to all channels
            # This is much faster than processing each channel separately
            gray = cv2.cvtColor(clean_image, cv2.COLOR_RGB2GRAY)
            deformed_gray, metadata = self._apply_deformation_grayscale(gray, severity)
            
            # Apply the same deformation pattern to RGB
            # Create a ratio mask from the deformation
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(gray > 0, deformed_gray.astype(float) / gray.astype(float), 1.0)
                ratio = np.clip(ratio, 0, 2)  # Limit ratio to reasonable range
            
            # Apply ratio to each channel
            deformed = clean_image.copy().astype(float)
            for c in range(3):
                deformed[:, :, c] *= ratio
            
            deformed = np.clip(deformed, 0, 255).astype(np.uint8)
            return deformed, metadata
        else:
            # Process grayscale directly
            return self._apply_deformation_grayscale(clean_image, severity)
    
    def _apply_deformation_grayscale(self, clean_image: np.ndarray,
                                    severity: Optional[DefectSeverity] = None) -> Tuple[np.ndarray, Dict]:
        """
        Apply deformations to grayscale image (internal method)
        """
        # Select severity if not specified
        if severity is None:
            severity = np.random.choice(
                list(self.SEVERITY_DISTRIBUTION.keys()),
                p=list(self.SEVERITY_DISTRIBUTION.values())
            )
        
        deformed = clean_image.copy()
        applied_defects = []
        metadata = {
            'severity': severity.value,
            'defects': []
        }
        
        # Apply defects based on severity
        if severity == DefectSeverity.CRITICAL:
            # Critical: Clear failure modes
            defect_type = random.choice(['bridging', 'severe_necking', 'missing_pattern', 'multiple'])
            
            if defect_type == 'bridging':
                deformed, bridges = self.process.bridging(
                    deformed, threshold_distance=5, probability=0.8
                )
                metadata['defects'].append({
                    'type': 'bridging',
                    'count': len(bridges)
                })
            
            elif defect_type == 'severe_necking':
                deformed = self.process.necking(deformed, severity='severe')
                metadata['defects'].append({'type': 'severe_necking'})
            
            elif defect_type == 'missing_pattern':
                # Missing patterns - MTO primary concern
                deformed, missing = self.process.missing_pattern(
                    deformed, missing_rate=0.2, missing_type='random'
                )
                metadata['defects'].append({
                    'type': 'missing_pattern',
                    'count': len(missing),
                    'missing_rate': 0.2
                })
            
            elif defect_type == 'multiple':
                # Multiple defects
                deformed = self.litho.cd_variation(deformed, variation_percent=20)
                deformed, missing = self.process.missing_pattern(deformed, missing_rate=0.15)
                metadata['defects'].extend([
                    {'type': 'cd_variation_20pct'},
                    {'type': 'missing_pattern', 'count': len(missing)}
                ])
        
        elif severity == DefectSeverity.MAJOR:
            # Major: 2-3 moderate defects
            defect_choice = random.choice(['cd_necking', 'partial_missing', 'bridging_cd'])
            
            if defect_choice == 'cd_necking':
                deformed = self.litho.cd_variation(deformed, variation_percent=15)
                metadata['defects'].append({'type': 'cd_variation_15pct'})
                
                if random.random() < 0.5:
                    deformed = self.process.necking(deformed, severity='medium')
                    metadata['defects'].append({'type': 'medium_necking'})
                else:
                    deformed, particles = self.process.micro_bridging(deformed)
                    metadata['defects'].append({
                        'type': 'micro_bridging',
                        'count': len(particles)
                    })
            
            elif defect_choice == 'partial_missing':
                # Partial missing patterns
                deformed, missing = self.process.missing_pattern(
                    deformed, missing_rate=0.1, missing_type='partial'
                )
                metadata['defects'].append({
                    'type': 'partial_missing_pattern',
                    'count': len(missing)
                })
                
                deformed = self.litho.corner_rounding(deformed, radius_range=(3, 5))
                metadata['defects'].append({'type': 'corner_rounding'})
            
            elif defect_choice == 'bridging_cd':
                deformed, _ = self.process.bridging(deformed, threshold_distance=8, probability=0.4)
                deformed = self.litho.cd_variation(deformed, variation_percent=12)
                metadata['defects'].extend([
                    {'type': 'moderate_bridging'},
                    {'type': 'cd_variation_12pct'}
                ])
        
        elif severity == DefectSeverity.MINOR:
            # Minor: Subtle defects
            deformed = self.litho.corner_rounding(deformed, radius_range=(2, 3))
            metadata['defects'].append({'type': 'corner_rounding_mild'})
            
            deformed = self.litho.line_edge_roughness(deformed, sigma=0.8, amplitude=1.5)
            metadata['defects'].append({'type': 'ler_mild'})
            
            if random.random() < 0.3:
                deformed = self.litho.cd_variation(deformed, variation_percent=8)
                metadata['defects'].append({'type': 'cd_variation_8pct'})
        
        # NORMAL: No defects applied
        
        return deformed, metadata
    
    def generate_dataset_batch(self, clean_images: List[np.ndarray],
                              samples_per_image: int = 5) -> List[Dict]:
        """
        Generate batch of synthetic data from clean images
        
        Args:
            clean_images: List of clean pattern images
            samples_per_image: Number of variations per image
        
        Returns:
            List of dataset samples with metadata
        """
        dataset = []
        
        for img_idx, clean_img in enumerate(clean_images):
            # Always include one clean sample
            dataset.append({
                'image': clean_img,
                'label': 'normal',
                'severity': 'normal',
                'defects': [],
                'source_idx': img_idx
            })
            
            # Generate defective samples with different severities
            for sample_idx in range(samples_per_image - 1):
                deformed, metadata = self.apply_deformation(clean_img)
                
                dataset.append({
                    'image': deformed,
                    'label': 'defective' if metadata['severity'] != 'normal' else 'normal',
                    'severity': metadata['severity'],
                    'defects': metadata['defects'],
                    'source_idx': img_idx,
                    'sample_idx': sample_idx
                })
        
        return dataset


def visualize_deformations():
    """Visualize different deformation types"""
    print("Deformation Engine - Visualization")
    print("=" * 70)
    
    # Create simple test pattern
    test_img = np.zeros((256, 256), dtype=np.uint8)
    
    # Draw some test features
    cv2.rectangle(test_img, (50, 50), (90, 200), 255, -1)  # Vertical bar
    cv2.rectangle(test_img, (110, 50), (150, 200), 255, -1)
    cv2.rectangle(test_img, (170, 50), (210, 200), 255, -1)
    
    # Apply different deformations
    litho = LithoDeformation()
    process = ProcessDefects()
    
    # Corner rounding
    rounded = litho.corner_rounding(test_img, radius_range=(3, 5), smoothness=3)
    cv2.imwrite("demo_corner_rounding.png", rounded)
    print("✓ Corner rounding demo saved")
    
    # LER
    ler = litho.line_edge_roughness(test_img, sigma=1.0, amplitude=2.0)
    cv2.imwrite("demo_ler.png", ler)
    print("✓ Line edge roughness demo saved")
    
    # CD variation
    cd_over = litho.cd_variation(test_img, variation_percent=15, mode='global_over')
    cv2.imwrite("demo_cd_over.png", cd_over)
    print("✓ CD variation (over) demo saved")
    
    # Bridging
    bridged, bridges = process.bridging(test_img, threshold_distance=10, probability=0.5)
    cv2.imwrite("demo_bridging.png", bridged)
    print(f"✓ Bridging demo saved ({len(bridges)} bridges)")
    
    # Necking
    necked = process.necking(test_img, severity='medium')
    cv2.imwrite("demo_necking.png", necked)
    print("✓ Necking demo saved")
    
    print("\n" + "=" * 70)
    print("Visualization complete! Check demo_*.png files")


if __name__ == "__main__":
    visualize_deformations()
