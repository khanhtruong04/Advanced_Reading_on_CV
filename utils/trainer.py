"""
Training utilities for Faster R-CNN
"""

import torch
import time
import numpy as np
from tqdm import tqdm
from collections import defaultdict


class FasterRCNNTrainer:
    """
    Trainer class for Faster R-CNN with comprehensive metrics tracking
    """

    def __init__(self, model, optimizer, device, class_weights=None):
        """
        Args:
            model: Faster R-CNN model
            optimizer: PyTorch optimizer
            device: Device to train on
            class_weights: Class weights for handling imbalance
        """
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.class_weights = class_weights

        # Loss tracking
        self.train_losses = []
        self.val_losses = []

        # Loss components tracking
        self.train_loss_classifier = []
        self.train_loss_box_reg = []
        self.train_loss_objectness = []
        self.train_loss_rpn_box_reg = []

        self.val_loss_classifier = []
        self.val_loss_box_reg = []
        self.val_loss_objectness = []
        self.val_loss_rpn_box_reg = []

        # Metrics tracking
        self.train_mAP = []
        self.val_mAP = []
        self.train_precision = []
        self.val_precision = []
        self.train_recall = []
        self.val_recall = []

        # Learning rate tracking
        self.learning_rates = []
        
        # Early stopping tracking
        self.best_val_loss = float('inf')
        self.patience_counter = 0

    def train_epoch(self, data_loader, epoch):
        """Train for one epoch"""
        self.model.train()

        epoch_loss = 0.0
        loss_components = defaultdict(float)

        pbar = tqdm(data_loader, desc=f"Epoch {epoch}")

        for images, targets in pbar:
            # Move to device
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            # Forward pass
            loss_dict = self.model(images, targets)

            # Calculate total loss
            losses = sum(loss for loss in loss_dict.values())

            # Backward pass
            self.optimizer.zero_grad()
            losses.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Update statistics
            epoch_loss += losses.item()
            for key, value in loss_dict.items():
                loss_components[key] += value.item()

            # Update progress bar
            pbar.set_postfix({"loss": f"{losses.item():.4f}"})

        # Average losses
        epoch_loss /= len(data_loader)
        for key in loss_components:
            loss_components[key] /= len(data_loader)

        self.train_losses.append(epoch_loss)

        # Track loss components
        self.train_loss_classifier.append(loss_components.get("loss_classifier", 0.0))
        self.train_loss_box_reg.append(loss_components.get("loss_box_reg", 0.0))
        self.train_loss_objectness.append(loss_components.get("loss_objectness", 0.0))
        self.train_loss_rpn_box_reg.append(loss_components.get("loss_rpn_box_reg", 0.0))

        return epoch_loss, dict(loss_components)

    @torch.no_grad()
    def validate(self, data_loader):
        """Validate model"""
        self.model.train()  # Keep in train mode to get losses

        val_loss = 0.0
        loss_components = defaultdict(float)

        for images, targets in tqdm(data_loader, desc="Validating"):
            # Move to device
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            # Forward pass
            loss_dict = self.model(images, targets)

            # Calculate total loss
            losses = sum(loss for loss in loss_dict.values())

            # Update statistics
            val_loss += losses.item()
            for key, value in loss_dict.items():
                loss_components[key] += value.item()

        # Average losses
        val_loss /= len(data_loader)
        for key in loss_components:
            loss_components[key] /= len(data_loader)

        self.val_losses.append(val_loss)

        # Track loss components
        self.val_loss_classifier.append(loss_components.get("loss_classifier", 0.0))
        self.val_loss_box_reg.append(loss_components.get("loss_box_reg", 0.0))
        self.val_loss_objectness.append(loss_components.get("loss_objectness", 0.0))
        self.val_loss_rpn_box_reg.append(loss_components.get("loss_rpn_box_reg", 0.0))

        return val_loss, dict(loss_components)

    def save_checkpoint(self, filepath, epoch, best_loss=None, **kwargs):
        """Save model checkpoint with all metrics"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            # Losses
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            # Loss components
            "train_loss_classifier": self.train_loss_classifier,
            "train_loss_box_reg": self.train_loss_box_reg,
            "train_loss_objectness": self.train_loss_objectness,
            "train_loss_rpn_box_reg": self.train_loss_rpn_box_reg,
            "val_loss_classifier": self.val_loss_classifier,
            "val_loss_box_reg": self.val_loss_box_reg,
            "val_loss_objectness": self.val_loss_objectness,
            "val_loss_rpn_box_reg": self.val_loss_rpn_box_reg,
            # Metrics
            "train_mAP": self.train_mAP,
            "val_mAP": self.val_mAP,
            "train_precision": self.train_precision,
            "val_precision": self.val_precision,
            "train_recall": self.train_recall,
            "val_recall": self.val_recall,
            "learning_rates": self.learning_rates,
            "best_loss": best_loss,
            **kwargs,
        }
        torch.save(checkpoint, filepath)

    def load_checkpoint(self, filepath):
        """Load model checkpoint with all metrics"""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Load losses
        self.train_losses = checkpoint.get("train_losses", [])
        self.val_losses = checkpoint.get("val_losses", [])

        # Load loss components
        self.train_loss_classifier = checkpoint.get("train_loss_classifier", [])
        self.train_loss_box_reg = checkpoint.get("train_loss_box_reg", [])
        self.train_loss_objectness = checkpoint.get("train_loss_objectness", [])
        self.train_loss_rpn_box_reg = checkpoint.get("train_loss_rpn_box_reg", [])
        self.val_loss_classifier = checkpoint.get("val_loss_classifier", [])
        self.val_loss_box_reg = checkpoint.get("val_loss_box_reg", [])
        self.val_loss_objectness = checkpoint.get("val_loss_objectness", [])
        self.val_loss_rpn_box_reg = checkpoint.get("val_loss_rpn_box_reg", [])

        # Load metrics
        self.train_mAP = checkpoint.get("train_mAP", [])
        self.val_mAP = checkpoint.get("val_mAP", [])
        self.train_precision = checkpoint.get("train_precision", [])
        self.val_precision = checkpoint.get("val_precision", [])
        self.train_recall = checkpoint.get("train_recall", [])
        self.val_recall = checkpoint.get("val_recall", [])
        self.learning_rates = checkpoint.get("learning_rates", [])

        return checkpoint
    
    def check_early_stopping(self, val_loss, patience=5, min_delta=0.001):
        """
        Check if training should stop early based on validation loss
        
        Args:
            val_loss: Current validation loss
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to consider as improvement
            
        Returns:
            should_stop: Boolean indicating if training should stop
            improved: Boolean indicating if validation loss improved
        """
        improved = False
        should_stop = False
        
        # Check if validation loss improved
        if val_loss < (self.best_val_loss - min_delta):
            self.best_val_loss = val_loss
            self.patience_counter = 0
            improved = True
        else:
            self.patience_counter += 1
            
        # Check if we should stop
        if self.patience_counter >= patience:
            should_stop = True
            
        return should_stop, improved


def get_lr_scheduler(optimizer, scheduler_type="step", **kwargs):
    """
    Get learning rate scheduler

    Args:
        optimizer: PyTorch optimizer
        scheduler_type: Type of scheduler ('step', 'cosine', 'plateau')
        **kwargs: Scheduler-specific arguments

    Returns:
        scheduler: PyTorch scheduler
    """
    if scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get("step_size", 5),
            gamma=kwargs.get("gamma", 0.1),
        )
    elif scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get("T_max", 50),
            eta_min=kwargs.get("eta_min", 1e-6),
        )
    elif scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=kwargs.get("factor", 0.1),
            patience=kwargs.get("patience", 5),
            verbose=True,
        )
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    return scheduler


def warmup_lr_scheduler(optimizer, warmup_iters, warmup_factor):
    """
    Create warmup learning rate scheduler

    Args:
        optimizer: PyTorch optimizer
        warmup_iters: Number of warmup iterations
        warmup_factor: Initial learning rate factor

    Returns:
        scheduler: Warmup scheduler
    """

    def f(x):
        if x >= warmup_iters:
            return 1
        alpha = float(x) / warmup_iters
        return warmup_factor * (1 - alpha) + alpha

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)
