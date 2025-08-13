"""
Data loading and preprocessing for Dota 2 mistake detection.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


class DotaReplayDataset(Dataset):
    """PyTorch Dataset for Dota 2 replay temporal data."""
    
    def __init__(self, sequences: np.ndarray, labels: np.ndarray, sequence_length: int = 60):
        """
        Args:
            sequences: Preprocessed feature sequences
            labels: Target labels (mistake indicators)
            sequence_length: Length of each temporal sequence
        """
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.FloatTensor(labels)
        self.sequence_length = sequence_length
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


class DataPreprocessor:
    """Handles data preprocessing for mistake detection model."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.temporal_features = [
            'health_percentage', 'mana_percentage', 'low_health_risk', 'low_mana_risk'
        ]
        self.core_features = [
            'm_iHealth', 'm_iMaxHealth', 'm_flMana', 'm_flMaxMana', 'm_iLevel',
            'm_iCurrentLevel', 'm_vecDataTeam.0000.m_iTotalEarnedGold',
            'm_vecDataTeam.0000.m_iTotalEarnedXP', 'CBodyComponent.m_cellX',
            'CBodyComponent.m_cellY', 'CBodyComponent.m_cellZ', 'm_flMoveSpeed',
            'm_vecDataTeam.0000.m_iGoldSpentOnItems', 'm_iLastHits', 'm_iDenies',
            'm_vecPlayerTeamData.0000.m_iKills', 'm_vecPlayerTeamData.0000.m_iDeaths'
        ]
    
    def load_data(self, csv_path: str) -> pd.DataFrame:
        """Load and basic clean the CSV data."""
        df = pd.read_csv(csv_path)
        
        # Filter for hero entities only
        hero_classes = df['class_name'].str.contains('CDOTA_Unit_Hero', na=False)
        df = df[hero_classes].copy()
        
        # Fill missing values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        # Sort by tick and entity for proper temporal ordering
        df = df.sort_values(['entity_index', 'tick']).reset_index(drop=True)
        
        return df
    
    def create_mistake_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create labels for mistake detection based on risk indicators."""
        df = df.copy()
        
        # Death-based mistakes (died within next 30 seconds)
        df['future_death'] = df.groupby('entity_index')['m_vecPlayerTeamData.0000.m_iDeaths'].shift(-60).fillna(0) > df['m_vecPlayerTeamData.0000.m_iDeaths']
        
        # Health-based mistakes (low health in dangerous situations)
        df['low_hp_mistake'] = (df['health_percentage'] < 30) & (df['low_health_risk'] == 1)
        
        # Economic mistakes (inefficient gold spending)
        df['gold_per_minute'] = df['m_vecDataTeam.0000.m_iTotalEarnedGold'] / (df['game_time_minutes'] + 0.1)
        df['low_gpm_mistake'] = df['gold_per_minute'] < df.groupby('game_time_minutes')['gold_per_minute'].transform('quantile', 0.25)
        
        # Positioning mistakes (isolated from team)
        # This is a simplified version - could be enhanced with team position analysis
        df['positioning_mistake'] = df['low_health_risk'] & (df['health_percentage'] < 50)
        
        # Combined mistake label
        df['mistake'] = (df['future_death'] | df['low_hp_mistake'] | 
                        df['low_gpm_mistake'] | df['positioning_mistake']).astype(int)
        
        return df
    
    def create_sequences(self, df: pd.DataFrame, sequence_length: int = 60) -> Tuple[np.ndarray, np.ndarray]:
        """Create temporal sequences for model training."""
        features = self.temporal_features + self.core_features
        available_features = [f for f in features if f in df.columns]
        self.feature_columns = available_features
        
        sequences = []
        labels = []
        
        # Group by entity (player) and create sequences
        for entity_id in df['entity_index'].unique():
            entity_data = df[df['entity_index'] == entity_id].copy()
            
            if len(entity_data) < sequence_length:
                continue
            
            # Create overlapping sequences
            for i in range(len(entity_data) - sequence_length + 1):
                sequence_data = entity_data.iloc[i:i+sequence_length]
                
                # Extract features
                sequence_features = sequence_data[available_features].values
                
                # Use the label from the end of the sequence
                sequence_label = sequence_data['mistake'].iloc[-1]
                
                sequences.append(sequence_features)
                labels.append(sequence_label)
        
        return np.array(sequences), np.array(labels)
    
    def fit_transform(self, df: pd.DataFrame, sequence_length: int = 60) -> Tuple[np.ndarray, np.ndarray]:
        """Fit preprocessor and transform data."""
        # Create mistake labels
        df = self.create_mistake_labels(df)
        
        # Create sequences
        sequences, labels = self.create_sequences(df, sequence_length)
        
        # Normalize features
        n_samples, seq_len, n_features = sequences.shape
        sequences_reshaped = sequences.reshape(-1, n_features)
        sequences_normalized = self.scaler.fit_transform(sequences_reshaped)
        sequences = sequences_normalized.reshape(n_samples, seq_len, n_features)
        
        return sequences, labels
    
    def transform(self, df: pd.DataFrame, sequence_length: int = 60) -> Tuple[np.ndarray, np.ndarray]:
        """Transform new data using fitted preprocessor."""
        # Create mistake labels
        df = self.create_mistake_labels(df)
        
        # Create sequences
        sequences, labels = self.create_sequences(df, sequence_length)
        
        # Normalize features
        n_samples, seq_len, n_features = sequences.shape
        sequences_reshaped = sequences.reshape(-1, n_features)
        sequences_normalized = self.scaler.transform(sequences_reshaped)
        sequences = sequences_normalized.reshape(n_samples, seq_len, n_features)
        
        return sequences, labels


def create_data_loaders(csv_path: str, 
                       batch_size: int = 32, 
                       sequence_length: int = 60,
                       test_size: float = 0.2,
                       val_size: float = 0.1) -> Dict[str, DataLoader]:
    """Create train, validation, and test data loaders."""
    
    preprocessor = DataPreprocessor()
    
    # Load and preprocess data
    df = preprocessor.load_data(csv_path)
    sequences, labels = preprocessor.fit_transform(df, sequence_length)
    
    print(f"Loaded {len(sequences)} sequences with {sequences.shape[2]} features")
    print(f"Positive samples (mistakes): {labels.sum()}/{len(labels)} ({labels.mean():.3f})")
    
    # Split data
    X_temp, X_test, y_temp, y_test = train_test_split(
        sequences, labels, test_size=test_size, random_state=42, stratify=labels
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size/(1-test_size), random_state=42, stratify=y_temp
    )
    
    # Create datasets
    train_dataset = DotaReplayDataset(X_train, y_train, sequence_length)
    val_dataset = DotaReplayDataset(X_val, y_val, sequence_length)
    test_dataset = DotaReplayDataset(X_test, y_test, sequence_length)
    
    # Create data loaders
    data_loaders = {
        'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
        'test': DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    }
    
    return data_loaders, preprocessor