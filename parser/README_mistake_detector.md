# Dota 2 Mistake Detection Feature Extractor

## Overview
This tool extracts 30 key properties from Dota 2 replay files optimized for temporal machine learning models to detect player mistakes.

## Usage
```bash
go run mistake_detector.go <replay_file.dem>
```

Example:
```bash
go run mistake_detector.go "../replays/8398831103_2080582722.dem"
```

## Output
Generates a CSV file: `mistake_detection_features_YYYY-MM-DD_HH-MM-SS.csv`

## Features Extracted (30 properties)

### Core Stats (8)
- `m_iHealth` - Current health
- `m_iMaxHealth` - Maximum health  
- `m_flMana` - Current mana
- `m_flMaxMana` - Maximum mana
- `m_iLevel` - Hero level
- `m_iCurrentLevel` - Current level
- `m_iTotalEarnedGold` - Total gold earned
- `m_iTotalEarnedXP` - Total XP earned

### Positioning & Movement (6)
- `CBodyComponent.m_cellX` - X coordinate
- `CBodyComponent.m_cellY` - Y coordinate
- `CBodyComponent.m_cellZ` - Z coordinate
- `CBodyComponent.m_angRotation` - Rotation angle
- `m_flMoveSpeed` - Movement speed
- `m_vecVelocity` - Velocity vector

### Economic Metrics (6)
- `m_iGoldSpentOnItems` - Gold spent on items
- `m_iGoldSpentOnConsumables` - Gold on consumables
- `m_iGoldSpentOnSupport` - Gold on support items
- `m_iGoldSpentOnBuybacks` - Gold on buybacks
- `m_iGoldLostToDeath` - Gold lost to death
- `m_iUnreliableGold` - Unreliable gold

### Combat & Performance (10)
- `m_iKills` - Kill count
- `m_iDeaths` - Death count
- `m_iAssists` - Assist count
- `m_iLastHits` - Last hits
- `m_iDenies` - Denies
- `m_iHeroDamage` - Hero damage dealt
- `m_iTowerDamage` - Tower damage
- `m_iHealingDone` - Healing done
- `m_bAlive` - Is alive status
- `m_lifeState` - Life state

## Temporal Features
Additional derived features for mistake detection:
- `game_time_minutes` - Game time in minutes
- `health_percentage` - Health as percentage of max
- `mana_percentage` - Mana as percentage of max
- `low_health_risk` - Binary risk indicator (health < 30%)
- `low_mana_risk` - Binary risk indicator (mana < 20%)

## Data Characteristics
- **Sampling Rate**: Every 15 ticks (~0.5 seconds)
- **Focus**: Hero entities and items
- **Format**: CSV with headers
- **Data Types**: Normalized for ML models

## Machine Learning Ready
The output is optimized for temporal models like:
- LSTM/GRU networks
- Transformer models
- Time series analysis
- Anomaly detection

## Dependencies
- Go with manta library (`github.com/dotabuff/manta`)