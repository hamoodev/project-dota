# Dota 2 Mistake Detection ML Project

A temporal machine learning project for detecting player mistakes in Dota 2 replays using sequence data.

## Project Structure

```
ml_training/
├── data/                   # Data storage directory
├── models/                 # Saved models and checkpoints
├── notebooks/              # Jupyter notebooks for analysis
├── src/
│   ├── models/            # Model architectures
│   ├── preprocessing/     # Data preprocessing modules
│   └── utils/            # Utilities and evaluation
├── tests/                 # Unit tests
├── train.py              # Main training script
└── requirements.txt      # Python dependencies
```

## Features

### Data Preprocessing
- **30 temporal features** extracted from Dota 2 replays
- **Mistake labeling** based on multiple indicators:
  - Future deaths (predictive)
  - Low health in dangerous situations
  - Economic inefficiencies
  - Poor positioning
- **Sequence creation** with temporal windowing
- **Feature normalization** for ML models

### Model Architectures

1. **LSTM-based Detector** (`LSTMMistakeDetector`)
   - Bidirectional LSTM layers
   - Multi-head attention mechanism
   - Dropout regularization
   - Classification head

2. **Transformer-based Detector** (`TransformerMistakeDetector`)
   - Multi-head self-attention
   - Positional encoding
   - Encoder-only architecture
   - Mean pooling aggregation

### Key Features
- **PyTorch Lightning** framework for scalable training
- **Comprehensive metrics** (Accuracy, F1, Precision, Recall, AUC)
- **Advanced callbacks** (Early stopping, LR scheduling)
- **TensorBoard logging** for training visualization

## Quick Start

### 1. Install Dependencies
```bash
cd ml_training
pip install -r requirements.txt
```

### 2. Prepare Data
Copy your generated CSV file from the Go parser:
```bash
cp ../parser/mistake_detection_features_*.csv ./data/
```

### 3. Train LSTM Model
```bash
python train.py --data_path "./data/mistake_detection_features_2025-08-13_15-10-46.csv" \
                --model_type lstm \
                --batch_size 32 \
                --sequence_length 60 \
                --hidden_size 128 \
                --max_epochs 100 \
                --gpus 1
```

### 4. Train Transformer Model
```bash
python train.py --data_path "./data/mistake_detection_features_2025-08-13_15-10-46.csv" \
                --model_type transformer \
                --batch_size 32 \
                --sequence_length 60 \
                --hidden_size 128 \
                --max_epochs 100 \
                --gpus 1
```

## Training Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--data_path` | Path to CSV data file | Required |
| `--model_type` | Model architecture (lstm/transformer) | lstm |
| `--batch_size` | Training batch size | 32 |
| `--sequence_length` | Temporal sequence length | 60 |
| `--hidden_size` | Model hidden dimension | 128 |
| `--num_layers` | Number of model layers | 2 |
| `--dropout` | Dropout rate | 0.3 |
| `--learning_rate` | Learning rate | 0.001 |
| `--max_epochs` | Maximum training epochs | 100 |
| `--gpus` | Number of GPUs (0 for CPU) | 0 |

## Model Performance

The models are designed to detect:
- **Positioning mistakes** (dangerous locations with low health)
- **Economic errors** (inefficient gold spending patterns)  
- **Combat mistakes** (poor engagement timing)
- **Resource management** (low mana during critical moments)

### Expected Metrics
- **Precision**: Focus on reducing false positives
- **Recall**: Catch actual mistakes effectively
- **F1-Score**: Balanced performance measure
- **Temporal Accuracy**: Mistake prediction timing

## Output Files

After training, you'll find:
- `models/checkpoints/` - Best model checkpoints
- `models/logs/` - TensorBoard training logs
- `models/preprocessor.pkl` - Fitted data preprocessor
- `evaluation_dashboard.html` - Interactive evaluation plots
- `evaluation_report.txt` - Detailed performance report

## Evaluation

The project includes comprehensive evaluation utilities:
- **ROC/PR curves** for threshold analysis
- **Confusion matrices** for error analysis
- **Temporal pattern analysis** for game-time insights
- **Interactive dashboards** for result visualization

## Usage Examples

### Basic Training
```bash
python train.py --data_path ./data/replay_features.csv --model_type lstm
```

### Advanced Training with GPU
```bash
python train.py \
  --data_path ./data/replay_features.csv \
  --model_type transformer \
  --batch_size 64 \
  --sequence_length 120 \
  --hidden_size 256 \
  --num_layers 4 \
  --dropout 0.2 \
  --learning_rate 0.0005 \
  --max_epochs 200 \
  --gpus 1
```

## Model Architecture Details

### LSTM Model
- **Bidirectional LSTM** captures past and future context
- **Multi-head attention** focuses on important time steps
- **Residual connections** improve gradient flow
- **Adaptive learning rate** with ReduceLROnPlateau

### Transformer Model  
- **Self-attention mechanism** models temporal dependencies
- **Positional encoding** maintains sequence information
- **Layer normalization** stabilizes training
- **Cosine annealing** learning rate schedule

## Next Steps

1. **Hyperparameter tuning** using Optuna or similar
2. **Cross-validation** for robust performance estimates
3. **Ensemble methods** combining multiple models
4. **Real-time inference** for live game analysis
5. **Feature importance analysis** for interpretability

## Dependencies

Key libraries:
- PyTorch & PyTorch Lightning
- scikit-learn & pandas
- Transformers (Hugging Face)
- TensorBoard & Weights & Biases
- Plotly & Seaborn for visualization