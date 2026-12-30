"""
Temperature Prediction Model: MLP Regressor

This module implements a Multi-Layer Perceptron (MLP) for predicting
temperature change (ΔT) in cold storage based on:
- Vehicle size (encoded: small=0, medium=1, large=2)
- Door open duration (in seconds)
- Current storage temperature (in °C)

The model learns the relationship between these factors and temperature
rise to provide accurate predictions for various scenarios.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from typing import Tuple, Optional, List, Dict
import numpy as np
from pathlib import Path
import json


class MLP(nn.Module):
    """
    Multi-Layer Perceptron for temperature prediction.
    
    Architecture:
        Input (3) → Hidden1 (hidden_dim) → ReLU → Dropout
                 → Hidden2 (hidden_dim) → ReLU → Dropout
                 → Output (1)
    
    Input features:
        - Vehicle size (encoded: small=0, medium=1, large=2)
        - Door duration (seconds, normalized)
        - Current temperature (°C, normalized)
    
    Output:
        - Predicted temperature change (ΔT in °C, can be positive/negative)
    """
    
    def __init__(
        self,
        in_dim: int = 3,
        hidden: int = 64,
        out_dim: int = 1,
        dropout: float = 0.2,
        num_layers: int = 2
    ):
        """
        Initialize MLP regressor.
        
        Args:
            in_dim: Input dimension (3: size, duration, temperature)
            hidden: Hidden layer dimension
            out_dim: Output dimension (1: ΔT)
            dropout: Dropout probability
            num_layers: Number of hidden layers (2 or 3)
        """
        super(MLP, self).__init__()
        
        self.in_dim = in_dim
        self.hidden = hidden
        self.out_dim = out_dim
        self.num_layers = num_layers
        
        layers = []
        
        # Input layer
        layers.append(nn.Linear(in_dim, hidden))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(hidden, out_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, in_dim)
        
        Returns:
            Output tensor of shape (batch_size, out_dim)
        """
        return self.net(x)


class TemperatureRegressorTrainer:
    """
    Trainer for temperature prediction MLP.
    
    Handles data preparation, model training, validation, and checkpointing.
    """
    
    def __init__(
        self,
        model: MLP,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5,
        device: str = 'cpu'
    ):
        """
        Initialize trainer.
        
        Args:
            model: MLP model instance
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization coefficient
            device: 'cpu' or 'cuda'
        """
        self.model = model
        self.device = device
        self.model.to(device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.loss_fn = nn.MSELoss()
        
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for x, y in train_loader:
            x = x.to(self.device)
            y = y.to(self.device)
            
            # Forward pass
            predictions = self.model(x)
            loss = self.loss_fn(predictions, y)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(1, num_batches)
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self, val_loader: DataLoader) -> float:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                
                predictions = self.model(x)
                loss = self.loss_fn(predictions, y)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(1, num_batches)
        self.val_losses.append(avg_loss)
        return avg_loss
    
    def fit(
        self,
        train_loader: DataLoader,
        num_epochs: int = 50,
        val_loader: Optional[DataLoader] = None,
        save_best: bool = True,
        checkpoint_dir: Optional[str] = None
    ) -> Dict:
        """
        Train model for multiple epochs.
        
        Args:
            train_loader: Training data loader
            num_epochs: Number of epochs to train
            val_loader: Optional validation data loader
            save_best: Whether to save best model
            checkpoint_dir: Directory to save checkpoints
        
        Returns:
            Training history dictionary
        """
        checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        if checkpoint_dir:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader)
            
            val_loss = 0.0
            if val_loader:
                val_loss = self.validate(val_loader)
                print(f"Epoch {epoch+1}/{num_epochs} - "
                      f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.6f}")
            
            # Save best model
            if save_best and checkpoint_dir:
                loss_to_check = val_loss if val_loader else train_loss
                if loss_to_check < best_loss:
                    best_loss = loss_to_check
                    self.save_checkpoint(checkpoint_dir / 'best_model.pth')
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_train_loss': min(self.train_losses) if self.train_losses else None,
            'best_val_loss': min(self.val_losses) if self.val_losses else None
        }
    
    def save_checkpoint(self, filepath: Path) -> None:
        """
        Save model checkpoint.
        
        Args:
            filepath: Path to save checkpoint
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, filepath)
    
    def load_checkpoint(self, filepath: Path) -> None:
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])


def create_synthetic_dataset(
    num_samples: int = 1000,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic training data for temperature prediction.
    
    Relationship: ΔT = 0.3 * size + 0.02 * duration - 0.1 * temp + noise
    
    Args:
        num_samples: Number of samples to generate
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (features, targets) as numpy arrays
    """
    np.random.seed(seed)
    
    # Generate features
    sizes = np.random.randint(0, 3, num_samples)  # 0, 1, 2
    durations = np.random.uniform(30, 600, num_samples)  # 30-600 seconds
    temps = np.random.uniform(-25, -10, num_samples)  # -25 to -10°C
    
    # Normalize features
    sizes_norm = sizes / 2.0  # 0 to 1
    durations_norm = durations / 600.0  # 0 to 1
    temps_norm = (temps + 15) / 15.0  # Normalize to 0-1 range (approx)
    
    X = np.column_stack([sizes_norm, durations_norm, temps_norm])
    
    # Generate targets with physics-based relationship
    # ΔT increases with size and duration, decreases with lower temperature
    delta_t = (
        0.3 * sizes +
        0.02 * (durations / 60.0) -  # Convert to minutes
        0.1 * np.abs(temps + 15) / 5.0 +
        np.random.normal(0, 0.2, num_samples)  # Add noise
    )
    
    y = delta_t.reshape(-1, 1)
    
    return X.astype(np.float32), y.astype(np.float32)


def train_temperature_model(
    num_samples: int = 1000,
    num_epochs: int = 50,
    batch_size: int = 32,
    checkpoint_dir: str = './temperature',
    device: str = 'cpu'
) -> MLP:
    """
    Train temperature prediction model with synthetic data.
    
    Args:
        num_samples: Number of synthetic samples
        num_epochs: Training epochs
        batch_size: Batch size
        checkpoint_dir: Directory to save model
        device: 'cpu' or 'cuda'
    
    Returns:
        Trained MLP model
    """
    # Create synthetic dataset
    X, y = create_synthetic_dataset(num_samples)
    
    # Split into train/val
    split_idx = int(0.8 * len(X))
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Create data loaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train)
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create and train model
    model = MLP(in_dim=3, hidden=64, num_layers=2)
    trainer = TemperatureRegressorTrainer(model, device=device)
    
    history = trainer.fit(
        train_loader,
        num_epochs=num_epochs,
        val_loader=val_loader,
        save_best=True,
        checkpoint_dir=checkpoint_dir
    )
    
    print(f"\nTraining complete!")
    print(f"  Best train loss: {history['best_train_loss']:.6f}")
    print(f"  Best val loss: {history['best_val_loss']:.6f}")
    print(f"  Model saved to: {checkpoint_dir}")
    
    return model


__all__ = [
    "MLP",
    "TemperatureRegressorTrainer",
    "create_synthetic_dataset",
    "train_temperature_model",
]


if __name__ == '__main__':
    # Example: Train model
    model = train_temperature_model(
        num_samples=1000,
        num_epochs=50,
        checkpoint_dir='./temperature/checkpoints'
    )
    
    # Example: Predict
    model.eval()
    example_input = torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float32)
    with torch.no_grad():
        prediction = model(example_input)
    print(f"Example prediction: ΔT = {prediction.item():.2f}°C")
