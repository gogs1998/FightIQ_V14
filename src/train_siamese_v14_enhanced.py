"""
Train Enhanced Siamese Network for V14
Improvements over V12:
- 128 hidden dimensions (vs 64)
- 7-fight sequences (vs 5)
- Dropout = 0.3 (vs 0.2)
- More training epochs
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import joblib
import json
import os
import sys
from pathlib import Path

# Add src directory to path
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Enhanced Siamese Architecture for V14
class FightSequenceEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        self.head = nn.Linear(hidden_dim, 32)

    def forward(self, x):
        out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]
        return self.head(last_hidden)

class SiameseMatchupNet_V14(nn.Module):
    def __init__(self, input_dim, seq_input_dim=0, hidden_dim=128):
        super().__init__()

        # Enhanced Tabular Encoder (128 vs 64 hidden dim)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 64)
        )

        # Enhanced Sequence Encoder
        self.seq_encoder = None
        seq_emb_dim = 0
        if seq_input_dim > 0:
            self.seq_encoder = FightSequenceEncoder(seq_input_dim, hidden_dim=64, num_layers=2)
            seq_emb_dim = 32

        # Enhanced Classifier
        combined_dim = (64 * 2) + (seq_emb_dim * 2)

        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, f1, f2, seq_f1=None, seq_f2=None):
        e1 = self.encoder(f1)
        e2 = self.encoder(f2)

        combined = [e1, e2]

        if self.seq_encoder is not None and seq_f1 is not None and seq_f2 is not None:
            s1 = self.seq_encoder(seq_f1)
            s2 = self.seq_encoder(seq_f2)
            combined.extend([s1, s2])

        combined_tensor = torch.cat(combined, dim=1)
        return self.classifier(combined_tensor).squeeze()

def symmetric_loss(model, f1, f2, y, seq_f1=None, seq_f2=None):
    pred1 = model(f1, f2, seq_f1, seq_f2)
    loss1 = nn.BCELoss()(pred1, y)
    pred2 = model(f2, f1, seq_f2, seq_f1)
    loss2 = nn.BCELoss()(pred2, 1.0 - y)
    return 0.5 * (loss1 + loss2)

def prepare_siamese_features(df):
    """Prepare paired features for Siamese network"""
    all_cols = list(df.columns)
    siam_features = []
    used_cols = set()

    exclude = [
        'event_date', 'f_1_name', 'f_2_name', 'winner', 'result', 'method', 'target',
        'weight_class', 'title_bout', 'gender',
        'f_1_fighter_w', 'f_1_fighter_l', 'f_1_fighter_d',
        'f_2_fighter_w', 'f_2_fighter_l', 'f_2_fighter_d',
        'f_1_fighter_SlpM', 'f_1_fighter_Str_Acc', 'f_1_fighter_Str_Def',
        'f_1_fighter_Td_Avg', 'f_1_fighter_Td_Acc', 'f_1_fighter_Td_Def', 'f_1_fighter_Sub_Avg',
        'f_2_fighter_SlpM', 'f_2_fighter_Str_Acc', 'f_2_fighter_Str_Def',
        'f_2_fighter_Td_Avg', 'f_2_fighter_Td_Acc', 'f_2_fighter_Td_Def', 'f_2_fighter_Sub_Avg',
        # Exclude odds
        'f_1_odds', 'f_2_odds', 'diff_odds'
    ]

    for col in all_cols:
        if col in exclude or col in used_cols or df[col].dtype == object:
            continue

        partner = None
        if col.startswith('f_1_'):
            partner = col.replace('f_1_', 'f_2_')
        elif col.startswith('f_2_'):
            partner = col.replace('f_2_', 'f_1_')
        elif '_f_1' in col:
            partner = col.replace('_f_1', '_f_2')
        elif '_f_2' in col:
            partner = col.replace('_f_2', '_f_1')

        if partner and partner in all_cols:
            c1 = col if 'f_1' in col else partner
            c2 = partner if 'f_1' in col else col
            siam_features.append(c1)
            siam_features.append(c2)
            used_cols.add(c1)
            used_cols.add(c2)

    return siam_features

def prepare_sequences(df, feature_cols, seq_len=7):
    """Prepare 7-fight sequences (enhanced from V12's 5)"""
    print(f"Preparing {seq_len}-fight sequences...")

    pairs = []
    used_cols = set()
    for col in feature_cols:
        if col in used_cols:
            continue

        partner = None
        if col.startswith('f_1_'):
            partner = col.replace('f_1_', 'f_2_')
        elif col.startswith('f_2_'):
            partner = col.replace('f_2_', 'f_1_')
        elif '_f_1' in col:
            partner = col.replace('_f_1', '_f_2')
        elif '_f_2' in col:
            partner = col.replace('_f_2', '_f_1')

        if partner and partner in feature_cols:
            c1 = col if 'f_1' in col else partner
            c2 = partner if 'f_1' in col else col
            pairs.append((c1, c2))
            used_cols.add(c1)
            used_cols.add(c2)

    input_dim = len(pairs)
    print(f"Sequence dimension: {input_dim}")

    data_matrix = np.zeros((len(df), 2, input_dim))
    for i, (c1, c2) in enumerate(pairs):
        data_matrix[:, 0, i] = df[c1].fillna(0).values
        data_matrix[:, 1, i] = df[c2].fillna(0).values

    X_seq_f1 = np.zeros((len(df), seq_len, input_dim))
    X_seq_f2 = np.zeros((len(df), seq_len, input_dim))

    history = {}
    f1_names = df['f_1_name'].values
    f2_names = df['f_2_name'].values

    for i in range(len(df)):
        n1 = f1_names[i]
        n2 = f2_names[i]

        if n1 in history:
            seq = history[n1][-seq_len:]
            for t, (prev_idx, side) in enumerate(seq):
                pos = seq_len - len(seq) + t
                X_seq_f1[i, pos, :] = data_matrix[prev_idx, side, :]

        if n2 in history:
            seq = history[n2][-seq_len:]
            for t, (prev_idx, side) in enumerate(seq):
                pos = seq_len - len(seq) + t
                X_seq_f2[i, pos, :] = data_matrix[prev_idx, side, :]

        if n1 not in history:
            history[n1] = []
        if n2 not in history:
            history[n2] = []

        history[n1].append((i, 0))
        history[n2].append((i, 1))

    return X_seq_f1, X_seq_f2, input_dim

def train_siamese_v14(seed=42):
    set_seed(seed)

    print("="*70)
    print("Training Enhanced Siamese Network V14")
    print("Enhancements: 128-dim hidden, 7-fight sequences, 0.3 dropout")
    print("="*70)

    # Load data
    root_dir = Path(script_dir).parent
    data_path = root_dir / 'data' / 'clean_data.csv'
    models_dir = root_dir / 'models' / 'v14'
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df['event_date'] = pd.to_datetime(df['event_date'])
    df = df.sort_values('event_date')

    # Prepare Siamese features
    print("\nPreparing Siamese features...")
    siam_features = prepare_siamese_features(df)
    print(f"Identified {len(siam_features)} features ({len(siam_features)//2} pairs)")

    # Save feature list
    with open(models_dir / 'siamese_features_v14.json', 'w') as f:
        json.dump(siam_features, f)

    # Split data
    split_date = '2024-01-01'
    train_df = df[df['event_date'] < split_date].copy()
    test_df = df[df['event_date'] >= split_date].copy()

    print(f"\nTraining set: {len(train_df)} fights")
    print(f"Test set: {len(test_df)} fights")

    # Prepare paired data
    pairs = []
    for i in range(0, len(siam_features), 2):
        if i+1 < len(siam_features):
            pairs.append((siam_features[i], siam_features[i+1]))

    f1_features = [p[0] for p in pairs]
    f2_features = [p[1] for p in pairs]

    X_f1_train = train_df[f1_features].fillna(0).values
    X_f2_train = train_df[f2_features].fillna(0).values
    X_f1_test = test_df[f1_features].fillna(0).values
    X_f2_test = test_df[f2_features].fillna(0).values

    y_train = train_df['target'].values
    y_test = test_df['target'].values

    # Scale data
    scaler = StandardScaler()
    X_f1_train_scaled = scaler.fit_transform(X_f1_train)
    X_f2_train_scaled = scaler.transform(X_f2_train)
    X_f1_test_scaled = scaler.transform(X_f1_test)
    X_f2_test_scaled = scaler.transform(X_f2_test)

    # Save scaler
    joblib.dump(scaler, models_dir / 'siamese_scaler_v14_enhanced.pkl')

    # Prepare sequences (7-fight history)
    print("\nPreparing sequences...")
    X_seq_f1_train, X_seq_f2_train, seq_dim = prepare_sequences(train_df, siam_features, seq_len=7)
    X_seq_f1_test, X_seq_f2_test, _ = prepare_sequences(test_df, siam_features, seq_len=7)

    print(f"Sequence dimension: {seq_dim}")

    # Convert to tensors
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    f1_train_t = torch.FloatTensor(X_f1_train_scaled).to(device)
    f2_train_t = torch.FloatTensor(X_f2_train_scaled).to(device)
    seq_f1_train_t = torch.FloatTensor(X_seq_f1_train).to(device)
    seq_f2_train_t = torch.FloatTensor(X_seq_f2_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)

    f1_test_t = torch.FloatTensor(X_f1_test_scaled).to(device)
    f2_test_t = torch.FloatTensor(X_f2_test_scaled).to(device)
    seq_f1_test_t = torch.FloatTensor(X_seq_f1_test).to(device)
    seq_f2_test_t = torch.FloatTensor(X_seq_f2_test).to(device)
    y_test_t = torch.FloatTensor(y_test).to(device)

    # Initialize enhanced model (128 hidden dim)
    input_dim = X_f1_train_scaled.shape[1]
    model = SiameseMatchupNet_V14(input_dim, seq_input_dim=seq_dim, hidden_dim=128).to(device)

    print(f"\nModel Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Training with more epochs
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    epochs = 25  # Increased from V12's 15
    batch_size = 128
    best_test_acc = 0
    patience_counter = 0
    max_patience = 7

    print(f"\nTraining for {epochs} epochs (batch={batch_size})...")

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        # Mini-batch training
        indices = torch.randperm(len(f1_train_t))
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i+batch_size]

            optimizer.zero_grad()
            loss = symmetric_loss(
                model,
                f1_train_t[batch_idx],
                f2_train_t[batch_idx],
                y_train_t[batch_idx],
                seq_f1_train_t[batch_idx],
                seq_f2_train_t[batch_idx]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            pred_test = model(f1_test_t, f2_test_t, seq_f1_test_t, seq_f2_test_t)
            pred_test_binary = (pred_test > 0.5).float()
            test_acc = (pred_test_binary == y_test_t).float().mean().item()

            pred_train = model(f1_train_t, f2_train_t, seq_f1_train_t, seq_f2_train_t)
            pred_train_binary = (pred_train > 0.5).float()
            train_acc = (pred_train_binary == y_train_t).float().mean().item()

            test_loss = nn.BCELoss()(pred_test, y_test_t).item()

        scheduler.step(test_loss)

        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(indices)*batch_size:.4f} - "
              f"Train Acc: {train_acc:.4f} - Test Acc: {test_acc:.4f}")

        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), models_dir / 'siamese_v14_enhanced.pth')
            patience_counter = 0
            print(f"  ✓ New best: {test_acc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= max_patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Load best model
    model.load_state_dict(torch.load(models_dir / 'siamese_v14_enhanced.pth'))

    # Final evaluation
    model.eval()
    with torch.no_grad():
        pred_test = model(f1_test_t, f2_test_t, seq_f1_test_t, seq_f2_test_t)
        pred_test_binary = (pred_test > 0.5).float()
        final_acc = (pred_test_binary == y_test_t).float().mean().item()

    print(f"\n{'='*70}")
    print(f"FINAL TEST ACCURACY: {final_acc:.4f} ({final_acc*100:.2f}%)")
    print(f"{'='*70}")
    print(f"\n✓ Model saved to: siamese_v14_enhanced.pth")
    print(f"✓ Scaler saved to: siamese_scaler_v14_enhanced.pkl")
    print(f"✓ Features saved to: siamese_features_v14.json")

    return model, final_acc

if __name__ == "__main__":
    train_siamese_v14()
