"""
Cold Storage System Modules
"""

from .size_estimator import (
    estimate_size_from_box,
    estimate_size_from_box_advanced,
    get_box_dimensions,
    get_box_area,
    get_relative_area,
)

__version__ = "1.0.0"

__all__ = [
    "estimate_size_from_box",
    "estimate_size_from_box_advanced",
    "get_box_dimensions",
    "get_box_area",
    "get_relative_area",
]
