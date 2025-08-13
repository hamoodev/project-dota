"""
Temporal neural network models for Dota 2 mistake detection.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from typing import Dict, Any, Optional
import torchmetrics


class LSTMMistakeDetector(pl.LightningModule):
    """LSTM-based model for detecting player mistakes in temporal sequences."""
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 128,
                 num_layers: int = 2,
                 dropout: float = 0.3,
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-5):
        """
        Args:
            input_size: Number of input features
            hidden_size: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization strength
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,  # *2 for bidirectional
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # Metrics
        self.train_accuracy = torchmetrics.Accuracy(task="binary")
        self.val_accuracy = torchmetrics.Accuracy(task="binary")
        self.train_f1 = torchmetrics.F1Score(task="binary")
        self.val_f1 = torchmetrics.F1Score(task="binary")
        self.train_precision = torchmetrics.Precision(task="binary")
        self.val_precision = torchmetrics.Precision(task="binary")
        self.train_recall = torchmetrics.Recall(task="binary")
        self.val_recall = torchmetrics.Recall(task="binary")
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        batch_size, seq_len, _ = x.shape
        
        # LSTM processing
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention
        attended_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Use the last time step for classification
        final_hidden = attended_out[:, -1, :]  # Shape: (batch_size, hidden_size * 2)
        
        # Classification
        logits = self.classifier(final_hidden)
        
        return logits.squeeze(-1)  # Shape: (batch_size,)
    
    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """Training step."""
        x, y = batch
        logits = self(x)
        
        # Calculate loss
        loss = F.binary_cross_entropy_with_logits(logits, y)
        
        # Calculate metrics
        preds = torch.sigmoid(logits) > 0.5
        
        self.train_accuracy(preds, y.int())
        self.train_f1(preds, y.int())
        self.train_precision(preds, y.int())
        self.train_recall(preds, y.int())
        
        # Log metrics
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', self.train_accuracy, on_epoch=True, prog_bar=True)
        self.log('train_f1', self.train_f1, on_epoch=True)
        self.log('train_precision', self.train_precision, on_epoch=True)
        self.log('train_recall', self.train_recall, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x, y = batch
        logits = self(x)
        
        # Calculate loss
        loss = F.binary_cross_entropy_with_logits(logits, y)
        
        # Calculate metrics
        preds = torch.sigmoid(logits) > 0.5
        
        self.val_accuracy(preds, y.int())
        self.val_f1(preds, y.int())
        self.val_precision(preds, y.int())
        self.val_recall(preds, y.int())
        
        # Log metrics
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_acc', self.val_accuracy, on_epoch=True, prog_bar=True)
        self.log('val_f1', self.val_f1, on_epoch=True, prog_bar=True)
        self.log('val_precision', self.val_precision, on_epoch=True)
        self.log('val_recall', self.val_recall, on_epoch=True)
        
        return loss
    
    def test_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """Test step."""
        x, y = batch
        logits = self(x)
        
        # Calculate loss
        loss = F.binary_cross_entropy_with_logits(logits, y)
        
        # Calculate metrics
        preds = torch.sigmoid(logits) > 0.5
        
        # Calculate metrics manually
        correct = (preds == y.int()).float()
        accuracy = correct.mean()
        
        # Calculate F1, precision, recall manually
        tp = ((preds == 1) & (y.int() == 1)).float().sum()
        fp = ((preds == 1) & (y.int() == 0)).float().sum()
        fn = ((preds == 0) & (y.int() == 1)).float().sum()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        # Log metrics
        self.log('test_loss', loss, on_epoch=True, prog_bar=True)
        self.log('test_acc', accuracy, on_epoch=True, prog_bar=True)
        self.log('test_f1', f1, on_epoch=True, prog_bar=True)
        self.log('test_precision', precision, on_epoch=True)
        self.log('test_recall', recall, on_epoch=True)
        
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss',
                'frequency': 1
            }
        }


class TransformerMistakeDetector(pl.LightningModule):
    """Transformer-based model for detecting player mistakes."""
    
    def __init__(self,
                 input_size: int,
                 d_model: int = 128,
                 nhead: int = 8,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-5):
        """
        Args:
            input_size: Number of input features
            d_model: Transformer model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
            learning_rate: Learning rate
            weight_decay: L2 regularization strength
        """
        super().__init__()
        self.save_hyperparameters()
        
        self.input_size = input_size
        self.d_model = d_model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
        
        # Metrics (same as LSTM model)
        self.train_accuracy = torchmetrics.Accuracy(task="binary")
        self.val_accuracy = torchmetrics.Accuracy(task="binary")
        self.train_f1 = torchmetrics.F1Score(task="binary")
        self.val_f1 = torchmetrics.F1Score(task="binary")
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the transformer model."""
        # Project input to model dimension
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoding
        encoded = self.transformer(x)
        
        # Use mean pooling across sequence dimension
        pooled = encoded.mean(dim=1)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits.squeeze(-1)
    
    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """Training step (same logic as LSTM)."""
        x, y = batch
        logits = self(x)
        
        loss = F.binary_cross_entropy_with_logits(logits, y)
        preds = torch.sigmoid(logits) > 0.5
        
        self.train_accuracy(preds, y.int())
        self.train_f1(preds, y.int())
        
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train_acc', self.train_accuracy, on_epoch=True, prog_bar=True)
        self.log('train_f1', self.train_f1, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """Validation step (same logic as LSTM)."""
        x, y = batch
        logits = self(x)
        
        loss = F.binary_cross_entropy_with_logits(logits, y)
        preds = torch.sigmoid(logits) > 0.5
        
        self.val_accuracy(preds, y.int())
        self.val_f1(preds, y.int())
        
        self.log('val_loss', loss, on_epoch=True, prog_bar=True)
        self.log('val_acc', self.val_accuracy, on_epoch=True, prog_bar=True)
        self.log('val_f1', self.val_f1, on_epoch=True, prog_bar=True)
        
        return loss
    
    def test_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        """Test step (same logic as LSTM)."""
        x, y = batch
        logits = self(x)
        
        loss = F.binary_cross_entropy_with_logits(logits, y)
        preds = torch.sigmoid(logits) > 0.5
        
        # Calculate metrics manually
        correct = (preds == y.int()).float()
        accuracy = correct.mean()
        
        # Calculate F1, precision, recall manually
        tp = ((preds == 1) & (y.int() == 1)).float().sum()
        fp = ((preds == 1) & (y.int() == 0)).float().sum()
        fn = ((preds == 0) & (y.int() == 1)).float().sum()
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        self.log('test_loss', loss, on_epoch=True, prog_bar=True)
        self.log('test_acc', accuracy, on_epoch=True, prog_bar=True)
        self.log('test_f1', f1, on_epoch=True, prog_bar=True)
        
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=100,
            eta_min=1e-6
        )
        
        return {'optimizer': optimizer, 'lr_scheduler': scheduler}


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer models."""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings."""
        x = x + self.pe[:x.size(1)].transpose(0, 1)
        return self.dropout(x)