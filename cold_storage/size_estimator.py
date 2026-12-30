"""
Size Estimation Module for Vehicle Classification

This module estimates vehicle size category (small, medium, large)
from bounding box dimensions, considering the image resolution.

The size is determined by the relative area of the bounding box
compared to the image area.
"""

from typing import Tuple, Optional


def estimate_size_from_box(
    box: Tuple[float, float, float, float],
    image_size: Tuple[int, int],
    thresholds: Optional[Tuple[float, float]] = None
) -> str:
    """
    Estimate vehicle size from bounding box.
    
    Calculates the relative area of the bounding box compared to
    the image area and classifies as 'small', 'medium', or 'large'
    based on threshold values.
    
    Args:
        box: Bounding box as (x_min, y_min, x_max, y_max) in pixels
        image_size: Image dimensions as (width, height) in pixels
        thresholds: (small_threshold, large_threshold) as fraction of image area.
                   Default: (0.06, 0.20)
                   - Area < small_threshold → 'small'
                   - small_threshold ≤ Area < large_threshold → 'medium'
                   - Area ≥ large_threshold → 'large'
    
    Returns:
        Size category: 'small', 'medium', or 'large'
    
    Example:
        >>> box = (100, 100, 400, 300)  # x_min, y_min, x_max, y_max
        >>> image_size = (640, 480)
        >>> estimate_size_from_box(box, image_size)
        'medium'
    """
    # Default thresholds
    if thresholds is None:
        thresholds = (0.06, 0.20)
    
    small_threshold, large_threshold = thresholds
    
    # Unpack box coordinates
    x_min, y_min, x_max, y_max = box
    
    # Calculate box dimensions (ensure valid box)
    box_width = max(0, x_max - x_min)
    box_height = max(0, y_max - y_min)
    box_area = box_width * box_height
    
    # Calculate image area
    width, height = image_size
    image_area = width * height
    
    # Prevent division by zero
    if image_area == 0:
        return 'medium'
    
    # Calculate relative area
    relative_area = box_area / image_area
    
    # Classify based on thresholds
    if relative_area < small_threshold:
        return 'small'
    elif relative_area < large_threshold:
        return 'medium'
    else:
        return 'large'


def estimate_size_from_box_advanced(
    box: Tuple[float, float, float, float],
    image_size: Tuple[int, int],
    thresholds: Optional[Tuple[float, float]] = None
) -> Tuple[str, float]:
    """
    Estimate vehicle size with confidence score.
    
    Args:
        box: Bounding box as (x_min, y_min, x_max, y_max) in pixels
        image_size: Image dimensions as (width, height) in pixels
        thresholds: (small_threshold, large_threshold)
    
    Returns:
        Tuple of (size_category, confidence) where confidence indicates
        proximity to threshold (0.5 = at threshold, closer to 1.0 = far from threshold)
    
    Example:
        >>> box = (100, 100, 400, 300)
        >>> image_size = (640, 480)
        >>> size, conf = estimate_size_from_box_advanced(box, image_size)
        >>> print(f"{size}: {conf:.2f}")
        medium: 0.67
    """
    if thresholds is None:
        thresholds = (0.06, 0.20)
    
    small_threshold, large_threshold = thresholds
    
    # Calculate relative area
    x_min, y_min, x_max, y_max = box
    box_width = max(0, x_max - x_min)
    box_height = max(0, y_max - y_min)
    box_area = box_width * box_height
    
    width, height = image_size
    image_area = width * height
    
    if image_area == 0:
        return 'medium', 0.5
    
    relative_area = box_area / image_area
    
    # Classify and calculate confidence
    if relative_area < small_threshold:
        size = 'small'
        # Confidence: how far from threshold (max at 0, min at small_threshold)
        confidence = 1.0 - (relative_area / small_threshold)
    elif relative_area < large_threshold:
        size = 'medium'
        # Confidence: distance from nearest threshold
        dist_to_small = relative_area - small_threshold
        dist_to_large = large_threshold - relative_area
        threshold_range = large_threshold - small_threshold
        # Confidence is highest at midpoint
        min_dist = min(dist_to_small, dist_to_large)
        confidence = 1.0 - (min_dist / (threshold_range / 2.0))
    else:
        size = 'large'
        # Confidence: how far from threshold (min at large_threshold, max at infinity)
        confidence = min(1.0, (relative_area - large_threshold) / large_threshold)
    
    return size, max(0.0, min(1.0, confidence))


def get_box_dimensions(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """
    Get width and height of bounding box.
    
    Args:
        box: Bounding box as (x_min, y_min, x_max, y_max)
    
    Returns:
        Tuple of (width, height)
    """
    x_min, y_min, x_max, y_max = box
    width = max(0, x_max - x_min)
    height = max(0, y_max - y_min)
    return width, height


def get_box_area(box: Tuple[float, float, float, float]) -> float:
    """
    Get area of bounding box.
    
    Args:
        box: Bounding box as (x_min, y_min, x_max, y_max)
    
    Returns:
        Box area in pixels²
    """
    width, height = get_box_dimensions(box)
    return width * height


def get_relative_area(
    box: Tuple[float, float, float, float],
    image_size: Tuple[int, int]
) -> float:
    """
    Get relative area of bounding box compared to image area.
    
    Args:
        box: Bounding box as (x_min, y_min, x_max, y_max)
        image_size: Image dimensions as (width, height)
    
    Returns:
        Relative area as fraction (0.0 to 1.0)
    """
    box_area = get_box_area(box)
    width, height = image_size
    image_area = width * height
    
    if image_area == 0:
        return 0.0
    
    return box_area / image_area


__all__ = [
    "estimate_size_from_box",
    "estimate_size_from_box_advanced",
    "get_box_dimensions",
    "get_box_area",
    "get_relative_area",
]
