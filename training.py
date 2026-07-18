import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/dataset.csv")
df = df.dropna(subset='label')

feature_cols = [
    'roa_positive', 'ocf_positive', 'd_roa', 'accruals',
    'd_leverage', 'd_current_ratio', 'no_new_shares',
    'd_gross_margin', 'd_asset_turnover',
    'current_ratio', 'de_ratio'
]

df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())

for col in ['current_ratio', 'de_ratio']:
    low  = df[col].quantile(0.01)
    high = df[col].quantile(0.99)
    df[col] = df[col].clip(low, high)

df = df.sort_values('period').reset_index(drop=True)
split = int(len(df) * 0.8)

X = df[feature_cols].values.astype('float32')
y = df['label'].values.astype('float32')

scaler = StandardScaler()
X_train = scaler.fit_transform(X[:split])
X_test  = scaler.transform(X[split:])

X_train = torch.tensor(X_train)
y_train = torch.tensor(y[:split])
X_test  = torch.tensor(X_test)
y_test  = torch.tensor(y[split:])


class FinancialMLP(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x).squeeze()

model = FinancialMLP(input_size = len(feature_cols))
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(200):
    model.train()
    optimizer.zero_grad()
    preds = model(X_train)
    loss  = criterion(preds, y_train)

    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        model.eval()
        with torch.no_grad():
            test_preds = (model(X_test) > 0.5).float()
            accuracy = (test_preds == y_test).float().mean().item()
            train_preds = (model(X_train) > 0.5).float()
            train_acc = (train_preds == y_train).float().mean().item()
        print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Train Acc: {train_acc:.3f} | Test Acc: {accuracy:.3f}")

model.eval()
with torch.no_grad():
    test_probs  = model(X_test)
    test_preds  = (test_probs > 0.5).float()
    accuracy    = (test_preds == y_test).float().mean().item()

print(f"\nFinal Test Accuracy: {accuracy:.3f}")


torch.save(model.state_dict(), "models/mlp.pth")

import pickle
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model saved.")
