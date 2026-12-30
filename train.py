"""
Smart Cold Storage System - Object Detection Model Training Script

This module provides a complete PyTorch training pipeline for fine-tuning
an object detection model (truck detection) using custom datasets.

Features:
- Support for YOLO and COCO annotation formats
- GPU/CPU device handling
- Comprehensive loss tracking
- Model checkpointing with best model saving
- Modular architecture for easy extension
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam, SGD
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import json
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# CUSTOM DATASET CLASS
# ============================================================================

class ObjectDetectionDataset(Dataset):
    """
    Custom PyTorch Dataset for object detection with support for multiple
    annotation formats (YOLO and COCO).
    
    Attributes:
        images_dir: Path to directory containing images
        annotations_dir: Path to directory containing annotations
        annotation_format: Either 'yolo' or 'coco'
        image_extensions: Tuple of supported image file extensions
    """
    
    def __init__(
        self,
        images_dir: str,
        annotations_dir: str,
        annotation_format: str = 'yolo',
        image_extensions: Tuple[str] = ('.jpg', '.jpeg', '.png')
    ):
        """
        Initialize the dataset.
        
        Args:
            images_dir: Path to directory containing images
            annotations_dir: Path to directory containing annotations
            annotation_format: Format of annotations ('yolo' or 'coco')
            image_extensions: Tuple of supported image extensions
        """
        self.images_dir = Path(images_dir)
        self.annotations_dir = Path(annotations_dir)
        self.annotation_format = annotation_format.lower()
        self.image_extensions = image_extensions
        
        # Validate format
        if self.annotation_format not in ['yolo', 'coco']:
            raise ValueError("annotation_format must be 'yolo' or 'coco'")
        
        # Collect image paths
        self.image_paths = self._collect_image_paths()
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {images_dir}")
        
        logger.info(f"Loaded {len(self.image_paths)} images from {images_dir}")
    
    def _collect_image_paths(self) -> List[Path]:
        """
        Collect all image paths from the images directory.
        
        Returns:
            List of Path objects for all images
        """
        image_paths = []
        for ext in self.image_extensions:
            image_paths.extend(self.images_dir.glob(f'*{ext}'))
            image_paths.extend(self.images_dir.glob(f'*{ext.upper()}'))
        
        return sorted(list(set(image_paths)))
    
    def _load_image(self, image_path: Path) -> np.ndarray:
        """
        Load an image from disk.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Image as numpy array (H, W, C)
        """
        try:
            from PIL import Image
            img = Image.open(image_path).convert('RGB')
            return np.array(img, dtype=np.float32)
        except ImportError:
            raise ImportError("Pillow is required. Install via: pip install Pillow")
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise
    
    def _load_yolo_annotations(self, annotation_path: Path) -> np.ndarray:
        """
        Load YOLO format annotations (normalized center coordinates and dimensions).
        
        YOLO format: <class_id> <x_center> <y_center> <width> <height>
        All values are normalized to [0, 1].
        
        Args:
            annotation_path: Path to the annotation file
            
        Returns:
            Array of shape (N, 5) where each row is [class_id, x, y, w, h]
        """
        if not annotation_path.exists():
            return np.array([], dtype=np.float32).reshape(0, 5)
        
        boxes = []
        try:
            with open(annotation_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        values = list(map(float, line.split()))
                        boxes.append(values)
            return np.array(boxes, dtype=np.float32)
        except Exception as e:
            logger.warning(f"Error loading YOLO annotations from {annotation_path}: {e}")
            return np.array([], dtype=np.float32).reshape(0, 5)
    
    def _load_coco_annotations(self, annotation_path: Path) -> np.ndarray:
        """
        Load COCO format annotations.
        
        COCO format: [x_min, y_min, width, height] in pixel coordinates
        
        Args:
            annotation_path: Path to the annotation file (JSON)
            
        Returns:
            Array of shape (N, 5) where each row is [class_id, x_min, y_min, w, h]
        """
        if not annotation_path.exists():
            return np.array([], dtype=np.float32).reshape(0, 5)
        
        try:
            with open(annotation_path, 'r') as f:
                data = json.load(f)
            
            boxes = []
            for annotation in data.get('annotations', []):
                class_id = annotation.get('category_id', 0)
                bbox = annotation.get('bbox', [0, 0, 0, 0])
                boxes.append([class_id] + bbox)
            
            return np.array(boxes, dtype=np.float32)
        except Exception as e:
            logger.warning(f"Error loading COCO annotations from {annotation_path}: {e}")
            return np.array([], dtype=np.float32).reshape(0, 5)
    
    def _load_annotations(self, image_path: Path) -> np.ndarray:
        """
        Load annotations for an image based on the specified format.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Array of bounding boxes and class IDs
        """
        # Construct annotation file path (replace extension)
        base_name = image_path.stem
        
        if self.annotation_format == 'yolo':
            annotation_path = self.annotations_dir / f'{base_name}.txt'
            return self._load_yolo_annotations(annotation_path)
        else:  # coco
            annotation_path = self.annotations_dir / f'{base_name}.json'
            return self._load_coco_annotations(annotation_path)
    
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Get a single sample from the dataset.

        Args:
            idx: Index of the sample

        Returns:
            Tuple of (image_tensor, target_dict) for torchvision compatibility
        """
        image_path = self.image_paths[idx]

        # Load image and normalize to [0, 1]
        image = self._load_image(image_path)
        image = image / 255.0

        # Convert to tensor and rearrange to (C, H, W)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float()

        # Load annotations
        annotations = self._load_annotations(image_path)

        if len(annotations) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)
        else:
            # Extract class IDs and bounding boxes
            labels = torch.from_numpy(annotations[:, 0]).long()
            boxes = torch.from_numpy(annotations[:, 1:5]).float()

            # Convert YOLO format to torchvision format if needed
            if self.annotation_format == 'yolo':
                # YOLO format: [x_center, y_center, width, height] (normalized)
                # Convert to [x_min, y_min, x_max, y_max] (absolute coordinates)
                height, width = image_tensor.shape[1:3]  # H, W after permute
                x_center, y_center, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]

                x_min = (x_center - w/2) * width
                y_min = (y_center - h/2) * height
                x_max = (x_center + w/2) * width
                y_max = (y_center + h/2) * height

                boxes = torch.stack([x_min, y_min, x_max, y_max], dim=1)

        target = {
            'boxes': boxes,
            'labels': labels
        }

        return image_tensor, target


# ============================================================================
# COLLATE FUNCTION FOR VARIABLE-SIZE OUTPUTS
# ============================================================================

def detection_collate_fn(batch):
    images = []
    targets = []
    for sample in batch:
        images.append(sample[0])
        targets.append(sample[1])
    return images, targets


# ============================================================================
# TRAINER CLASS
# ============================================================================ 
class ObjectDetectionTrainer:
    """
    Trainer class for object detection models with support for training,
    validation, and model checkpointing.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer_type: str = 'adam',
        learning_rate: float = 1e-3,
        num_epochs: int = 10,
        device: str = 'auto',
        checkpoint_dir: str = './checkpoints'
    ):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: DataLoader for training data
            val_loader: Optional DataLoader for validation data
            optimizer_type: 'adam' or 'sgd'
            learning_rate: Learning rate for optimizer
            num_epochs: Number of training epochs
            device: 'cpu', 'cuda', or 'auto' (auto-detect)
            checkpoint_dir: Directory to save checkpoints
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Set device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
        self.model.to(self.device)
        
        # Initialize optimizer
        if optimizer_type.lower() == 'adam':
            self.optimizer = Adam(self.model.parameters(), lr=learning_rate)
        elif optimizer_type.lower() == 'sgd':
            self.optimizer = SGD(self.model.parameters(), lr=learning_rate, momentum=0.9)
        else:
            raise ValueError("optimizer_type must be 'adam' or 'sgd'")
        
        # Loss function (not needed for torchvision models - they compute their own losses)
        # self.loss_fn = ObjectDetectionLoss(num_classes=1)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_loss = float('inf')
    
    def train_epoch(self) -> float:
        """Execute one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (images, targets) in enumerate(self.train_loader):
            images = [image.to(self.device) for image in images]
            targets = [{k: v.to(self.device) for k, v in target.items()} for target in targets]
            
            self.optimizer.zero_grad()
            loss_dict = self.model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            losses.backward()
            self.optimizer.step()
            
            total_loss += losses.item()
            num_batches += 1
            
            if (batch_idx + 1) % max(1, len(self.train_loader) // 10) == 0:
                logger.info(f"Batch [{batch_idx + 1}/{len(self.train_loader)}] Loss: {total_loss/num_batches:.4f}")
        
        return total_loss / num_batches
    
    def validate(self) -> float:
        """Validate model on validation set."""
        if not self.val_loader:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(self.val_loader):
                images = [image.to(self.device) for image in images]
                targets = [{k: v.to(self.device) for k, v in target.items()} for target in targets]
                
                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                
                total_loss += losses.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def save_checkpoint(self, epoch, is_best):
        """حفظ نسخة احتياطية (Checkpoint) للاستكمال."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss
        }
        latest_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        torch.save(checkpoint, latest_path)
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            logger.info(f"🌟 New best model saved at: {best_path}")

    def train(self):
        """دالة التدريب الرئيسية مع ميزة الاستكمال."""
        start_epoch = 1
        latest_ckpt_path = self.checkpoint_dir / 'latest_checkpoint.pth'
        
        if latest_ckpt_path.exists():
            try:
                logger.info(f"🔄 Resuming from checkpoint: {latest_ckpt_path}")
                checkpoint = torch.load(latest_ckpt_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                start_epoch = checkpoint['epoch'] + 1
                self.best_loss = checkpoint.get('best_loss', self.best_loss)
                logger.info(f"✅ Loaded! Starting from epoch {start_epoch}")
            except Exception as e:
                logger.warning(f"⚠️ Could not load checkpoint, starting fresh: {e}")

        logger.info(f"Starting training for {self.num_epochs} epochs...")
        
        for epoch in range(start_epoch, self.num_epochs + 1):
            logger.info(f"\n{'='*20} Epoch {epoch}/{self.num_epochs} {'='*20}")
            
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            logger.info(f"Epoch {epoch} - Training Loss: {train_loss:.6f}")
            
            if self.val_loader:
                val_loss = self.validate()
                self.val_losses.append(val_loss)
                logger.info(f"Epoch {epoch} - Validation Loss: {val_loss:.6f}")
                
                is_best = val_loss < self.best_loss
                if is_best:
                    self.best_loss = val_loss
            else:
                is_best = train_loss < self.best_loss
                if is_best:
                    self.best_loss = train_loss
            
            self.save_checkpoint(epoch, is_best)
        
        logger.info(f"\n{'='*20} Training Complete {'='*20}")
        logger.info(f"Best Loss: {self.best_loss:.6f}")
        logger.info(f"Checkpoints saved to: {self.checkpoint_dir}")
    
    def infer(self, image: torch.Tensor) -> Dict:
        """
        Run inference on a single image using the best saved model.
        
        Args:
            image: Input image tensor
        
        Returns:
            Detection results
        """
        # Load best model
        best_path = self.checkpoint_dir / 'best_model.pth'
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            logger.info(f"Loaded best model from: {best_path}")
        
        self.model.eval()
        with torch.no_grad():
            image = image.to(self.device)
            if image.dim() == 3:
                image = image.unsqueeze(0)
            
            outputs = self.model([image])
        
        return outputs[0] if outputs else {}


# ============================================================================
# MAIN TRAINING SCRIPT
# ============================================================================

def main():
    """Main training script entry point."""
    
    # ========== CONFIGURATION ==========
    # Dataset configuration
    TRAIN_IMAGES_DIR = './data/train/images'
    TRAIN_ANNOTATIONS_DIR = './data/train/labels'  # Changed to 'labels' for Kaggle YOLO format
    VAL_IMAGES_DIR = './data/val/images'
    VAL_ANNOTATIONS_DIR = './data/val/labels'  # Changed to 'labels' for Kaggle YOLO format
    ANNOTATION_FORMAT = 'yolo'  # 'yolo' or 'coco'
    
    # Training configuration
    BATCH_SIZE = 8
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-3
    OPTIMIZER_TYPE = 'adam'  # 'adam' or 'sgd'
    NUM_WORKERS = 4
    
    # Device configuration
    DEVICE = 'auto'  # 'cpu', 'cuda', or 'auto'
    
    # Checkpoint configuration
    CHECKPOINT_DIR = './checkpoints'
    
    logger.info("Smart Cold Storage System - Object Detection Training")
    logger.info(f"Configuration:")
    logger.info(f"  Batch Size: {BATCH_SIZE}")
    logger.info(f"  Epochs: {NUM_EPOCHS}")
    logger.info(f"  Learning Rate: {LEARNING_RATE}")
    logger.info(f"  Optimizer: {OPTIMIZER_TYPE}")
    logger.info(f"  Annotation Format: {ANNOTATION_FORMAT}")
    
    # ========== DATA LOADING ==========
    try:
        train_dataset = ObjectDetectionDataset(
            images_dir=TRAIN_IMAGES_DIR,
            annotations_dir=TRAIN_ANNOTATIONS_DIR,
            annotation_format=ANNOTATION_FORMAT
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            collate_fn=detection_collate_fn
        )
        
        logger.info(f"Train DataLoader created with {len(train_loader)} batches")
        
        # Optional: Load validation data
        val_loader = None
        if os.path.exists(VAL_IMAGES_DIR):
            val_dataset = ObjectDetectionDataset(
                images_dir=VAL_IMAGES_DIR,
                annotations_dir=VAL_ANNOTATIONS_DIR,
                annotation_format=ANNOTATION_FORMAT
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                collate_fn=detection_collate_fn
            )
            
            logger.info(f"Validation DataLoader created with {len(val_loader)} batches")
        
    except Exception as e:
        logger.error(f"Error loading datasets: {e}")
        logger.info("\nPlease ensure your dataset structure is:")
        logger.info("  ./data/train/images/ - Training images")
        logger.info("  ./data/train/annotations/ - Training annotations")
        logger.info("  ./data/val/images/ - (Optional) Validation images")
        logger.info("  ./data/val/annotations/ - (Optional) Validation annotations")
        return
    
    # ========== MODEL LOADING ==========
    try:
        from cold_storage.detection.model import build_detection_model
        model = build_detection_model(num_classes=1)  # 1 class: truck
        logger.info("Object detection model loaded successfully")
    except ImportError:
        logger.error("Cannot import build_detection_model from cold_storage.detection.model")
        logger.info("Creating torchvision Faster R-CNN model as fallback...")
        
        # Fallback: Use torchvision Faster R-CNN
        try:
            from torchvision.models.detection import fasterrcnn_resnet50_fpn
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            
            # Load pre-trained model
            model = fasterrcnn_resnet50_fpn(pretrained=True)
            
            # Replace the classifier with a new one for our number of classes
            num_classes = 7  # 6 classes (truck, car, pedestrian, bicycle, motorcycle, buss) + background
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
            
            logger.info("Torchvision Faster R-CNN model loaded successfully")
        except ImportError:
            logger.error("torchvision not available. Please install: pip install torchvision")
            return
    
    # ========== TRAINING ==========
    trainer = ObjectDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer_type=OPTIMIZER_TYPE,
        learning_rate=LEARNING_RATE,
        num_epochs=NUM_EPOCHS,
        device=DEVICE,
        checkpoint_dir=CHECKPOINT_DIR
    )
    
    trainer.train()
    
    # ========== INFERENCE EXAMPLE ==========
    logger.info("\n" + "="*70)
    logger.info("INFERENCE MODE: Testing best model")
    logger.info("="*70)
    
    try:
        # Load a random validation image for testing
        if val_loader:
            for images, targets in val_loader:
                # Run inference on first image
                test_image = images[0].to(trainer.device)
                results = trainer.infer(test_image)
                
                logger.info(f"Inference Results:")
                if 'boxes' in results:
                    logger.info(f"  Detections: {len(results['boxes'])} objects")
                    for i, (box, score) in enumerate(zip(results['boxes'], results['scores'])):
                        logger.info(f"    Object {i+1}: Box={box.tolist()}, Score={score:.4f}")
                break
    except Exception as e:
        logger.warning(f"Inference example failed: {e}")



if __name__ == '__main__':
    main()
