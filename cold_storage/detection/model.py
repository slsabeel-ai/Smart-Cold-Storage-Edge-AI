"""
Smart Cold Storage System - Object Detection Model

This module provides the object detection model for truck detection
using PyTorch and torchvision.
"""

import torch
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_detection_model(num_classes: int = 1, pretrained: bool = True):
    """
    Build a Faster R-CNN model for object detection.

    Args:
        num_classes: Number of object classes (excluding background)
        pretrained: Whether to use pre-trained weights

    Returns:
        PyTorch model ready for training/inference
    """
    # Load pre-trained Faster R-CNN model
    if pretrained:
        model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    else:
        model = fasterrcnn_resnet50_fpn(weights=None)

    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # Replace the pre-trained head with a new one
    # num_classes + 1 because we need to include background class
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)

    return model


def get_model_summary(model: nn.Module):
    """
    Print a summary of the model architecture.

    Args:
        model: PyTorch model
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model Summary:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")


if __name__ == "__main__":
    # Test model creation
    model = build_detection_model(num_classes=1)
    get_model_summary(model)

    # Test with dummy input
    model.eval()
    with torch.no_grad():
        dummy_image = torch.randn(1, 3, 224, 224)
        outputs = model([dummy_image])
        print(f"Model output keys: {list(outputs[0].keys())}")