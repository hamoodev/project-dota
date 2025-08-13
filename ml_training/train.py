"""
Training script for Dota 2 mistake detection models.
"""
import os
import argparse
from pathlib import Path
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import torch

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent / "src"))

from src.preprocessing.data_loader import create_data_loaders
from src.models.temporal_model import LSTMMistakeDetector, TransformerMistakeDetector


def main():
    parser = argparse.ArgumentParser(description="Train Dota 2 mistake detection model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to CSV data file")
    parser.add_argument("--model_type", type=str, default="lstm", choices=["lstm", "transformer"], help="Model architecture")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--sequence_length", type=int, default=60, help="Sequence length (time steps)")
    parser.add_argument("--max_epochs", type=int, default=100, help="Maximum training epochs")
    parser.add_argument("--hidden_size", type=int, default=128, help="Hidden size for LSTM")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of layers")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument("--gpus", type=int, default=0, help="Number of GPUs (0 for CPU)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="./models", help="Output directory for models")
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    pl.seed_everything(args.seed)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("Loading and preprocessing data...")
    data_loaders, preprocessor = create_data_loaders(
        csv_path=args.data_path,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        test_size=0.2,
        val_size=0.1
    )
    
    # Get input size from first batch
    sample_batch = next(iter(data_loaders['train']))
    input_size = sample_batch[0].shape[-1]
    print(f"Input size: {input_size} features")
    
    # Initialize model
    if args.model_type == "lstm":
        model = LSTMMistakeDetector(
            input_size=input_size,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay
        )
    elif args.model_type == "transformer":
        model = TransformerMistakeDetector(
            input_size=input_size,
            d_model=args.hidden_size,
            nhead=8,
            num_layers=args.num_layers,
            dropout=args.dropout,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay
        )
    
    print(f"Initialized {args.model_type.upper()} model with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=output_dir / "checkpoints",
            filename=f"{args.model_type}-{{epoch:02d}}-{{val_f1:.3f}}",
            monitor="val_f1",
            mode="max",
            save_top_k=3,
            save_last=True
        ),
        EarlyStopping(
            monitor="val_f1",
            mode="max",
            patience=15,
            verbose=True
        ),
        LearningRateMonitor(logging_interval="epoch")
    ]
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=output_dir / "logs",
        name=f"dota_mistake_detection_{args.model_type}",
        version=None
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if args.gpus > 0 else "cpu",
        devices=args.gpus if args.gpus > 0 else "auto",
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=1.0,
        deterministic=True,
        log_every_n_steps=10,
        val_check_interval=0.25,  # Check validation 4 times per epoch
    )
    
    print("Starting training...")
    trainer.fit(model, data_loaders['train'], data_loaders['val'])
    
    # Test the best model
    print("Testing best model...")
    best_model_path = callbacks[0].best_model_path
    if best_model_path:
        best_model = model.__class__.load_from_checkpoint(best_model_path)
        test_results = trainer.test(best_model, data_loaders['test'])
        print("Test Results:", test_results)
    
    # Save preprocessor
    import pickle
    preprocessor_path = output_dir / "preprocessor.pkl"
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    print(f"Preprocessor saved to {preprocessor_path}")
    
    print("Training completed!")
    print(f"Best model saved at: {best_model_path}")
    print(f"Logs saved at: {logger.log_dir}")


if __name__ == "__main__":
    main()