import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "cicids_adversarial_detector_dataset.csv")

print("Loading dataset from:", csv_path)

df = pd.read_csv(csv_path)

print(df.shape)
print(df["is_adversarial"].value_counts())

drop_cols = [
    "true_label",
    "original_prediction",
    "adversarial_prediction",
    "epsilon",
    "attack_success",
    "is_adversarial"
]

X = df.drop(columns=drop_cols)
y = df["is_adversarial"]

from sklearn.preprocessing import StandardScaler

scaler_det = StandardScaler()
X_scaled = scaler_det.fit_transform(X)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

import torch

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train.values, dtype=torch.long)
y_test  = torch.tensor(y_test.values, dtype=torch.long)

from torch.utils.data import TensorDataset, DataLoader

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=512, shuffle=True)
test_loader  = DataLoader(TensorDataset(X_test, y_test), batch_size=512)

import torch.nn as nn

class AdversarialDetector(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),

            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)

model = AdversarialDetector(X_train.shape[1])

import torch.optim as optim

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

epochs = 15

for epoch in range(epochs):
    model.train()
    correct = 0
    total = 0
    loss_sum = 0

    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item()
        pred = outputs.argmax(1)
        correct += (pred == y_batch).sum().item()
        total += y_batch.size(0)

    print(f"Epoch {epoch+1} | Loss {loss_sum:.3f} | Train Acc {100*correct/total:.2f}%")

model.eval()
correct = 0
total = 0

all_preds=[]
all_labels=[]

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        outputs = model(x_batch)
        preds = outputs.argmax(1)

        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)

        all_preds.extend(preds.numpy())
        all_labels.extend(y_batch.numpy())

print("Test Accuracy:", 100*correct/total)

from sklearn.metrics import classification_report
print(classification_report(all_labels, all_preds))
torch.save(model.state_dict(), "detector_model.pth")
