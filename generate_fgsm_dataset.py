import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


# RECREATE MODEL ARCHITECTURE (must match training exactly)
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

checkpoint = torch.load("cicids_ids_model.pth", map_location="cpu", weights_only=False)


scaler = checkpoint["scaler"]
le = checkpoint["label_encoder"]

input_dim = len(scaler.mean_)          # number of features
num_classes = len(le.classes_)         # number of labels

model = IDSModel(input_dim, num_classes)
model.load_state_dict(checkpoint["model"])
model.eval()

def fgsm_attack(model, x, y, epsilon):
    x_adv = x.clone().detach().requires_grad_(True)

    outputs = model(x_adv)
    loss = nn.CrossEntropyLoss()(outputs, y)

    model.zero_grad()
    loss.backward()

    grad_sign = x_adv.grad.sign()
    x_adv = x_adv + epsilon * grad_sign

    return x_adv.detach()

import os

folder = "cicids2017"

dfs = []
for root, dirs, files in os.walk(folder):
    for file in files:
        if file.endswith(".parquet"):
            dfs.append(pd.read_parquet(os.path.join(root, file)))

data = pd.concat(dfs, ignore_index=True)

samples_per_class = 20000

balanced = []
for label in data['Label'].unique():
    subset = data[data['Label'] == label]
    balanced.append(subset.sample(min(len(subset), samples_per_class), random_state=42))

data = pd.concat(balanced).reset_index(drop=True)

data.columns = data.columns.str.strip()
data.replace([np.inf, -np.inf], np.nan, inplace=True)
data.dropna(inplace=True)
data.drop_duplicates(inplace=True)

y = le.transform(data['Label'])
X = data.drop('Label', axis=1).astype('float32')

X_scaled = scaler.transform(X)

from sklearn.model_selection import train_test_split

_, X_test, _, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
import torch

X_tensor = torch.tensor(X_test, dtype=torch.float32)
y_tensor = torch.tensor(y_test, dtype=torch.long)

print("FGSM dataset size:", X_tensor.shape)

# X_test, y_test should be loaded same as before
X_tensor = torch.tensor(X_test, dtype=torch.float32)
y_tensor = torch.tensor(y_test, dtype=torch.long)

epsilons = [0.01, 0.03, 0.05, 0.1]
adv_rows = []

for eps in epsilons:
    print("Generating FGSM with epsilon:", eps)

    for i in range(len(X_tensor)):
        x = X_tensor[i].unsqueeze(0)
        y = y_tensor[i].unsqueeze(0)

        # original prediction
        orig_pred = torch.argmax(model(x), dim=1).item()

        # adversarial example
        x_adv = fgsm_attack(model, x, y, eps)

        adv_pred = torch.argmax(model(x_adv), dim=1).item()

        success = int(orig_pred != adv_pred)

        row = list(x_adv.squeeze().numpy())
        row += [y.item(), orig_pred, adv_pred, eps, success]

        adv_rows.append(row)
columns = list(X.columns) + [
    "true_label",
    "original_prediction",
    "adversarial_prediction",
    "epsilon",
    "attack_success"
]

adv_df = pd.DataFrame(adv_rows, columns=columns)

adv_df.to_csv("cicids_fgsm_adversarial_dataset.csv", index=False)

print("Saved adversarial dataset:", adv_df.shape)

