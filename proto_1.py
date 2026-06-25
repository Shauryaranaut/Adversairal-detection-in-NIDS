import pandas as pd
import numpy as np
import os

import os
import pandas as pd

folder = "cicids2017"
dfs = []

for root, dirs, files in os.walk(folder):
    for file in files:
        if file.endswith(".parquet"):
            path = os.path.join(root, file)
            print("Loading:", path)

            df = pd.read_parquet(path)
            dfs.append(df)

print("Total files loaded:", len(dfs))
data = pd.concat(dfs, ignore_index=True)

print("Dataset shape:", data.shape)
print(data.head())

# class-balanced sampling
samples_per_class = 20000   # safe for laptops (~200k rows total)

balanced_data = []

for label in data['Label'].unique():
    subset = data[data['Label'] == label]
    balanced_subset = subset.sample(min(len(subset), samples_per_class), random_state=42)
    balanced_data.append(balanced_subset)

data = pd.concat(balanced_data).reset_index(drop=True)

print("Balanced shape:", data.shape)
print(data['Label'].value_counts())


import numpy as np

data.columns = data.columns.str.strip()

# replace infinities
data.replace([np.inf, -np.inf], np.nan, inplace=True)

# drop missing
data.dropna(inplace=True)

# remove duplicates
data.drop_duplicates(inplace=True)

print("After cleaning:", data.shape)


from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y = le.fit_transform(data['Label'])

X = data.drop('Label', axis=1)

print("Classes:", list(le.classes_))

X = X.astype('float32')

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

import torch

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test  = torch.tensor(y_test, dtype=torch.long)

from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X_train, y_train)
test_dataset  = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=512, shuffle=False)

import torch.nn as nn

class IDSModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

model = IDSModel(X_train.shape[1], len(le.classes_))

import torch.optim as optim

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0007)

epochs = 20

for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.3f} | Train Acc: {acc:.2f}%")

model.eval()
correct = 0
total = 0

all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.numpy())
        all_labels.extend(labels.numpy())

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

print("Test Accuracy:", 100 * correct / total)

from sklearn.metrics import classification_report

print(classification_report(all_labels, all_preds, target_names=le.classes_))

torch.save({
    "model": model.state_dict(),
    "scaler": scaler,
    "label_encoder": le
}, "cicids_ids_model.pth")

