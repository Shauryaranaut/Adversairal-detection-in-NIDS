import torch.nn as nn
import torch
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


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

checkpoint = torch.load(os.path.join(BASE_DIR,"cicids_ids_model.pth"),
                        map_location="cpu",
                        weights_only=False)

scaler = checkpoint["scaler"]
le = checkpoint["label_encoder"]



ids_model = IDSModel(len(scaler.mean_), len(le.classes_))
ids_model.load_state_dict(checkpoint["model"])
ids_model.eval()



detector = AdversarialDetector(len(scaler.mean_))
detector.load_state_dict(torch.load(os.path.join(BASE_DIR,"detector_model.pth")))
detector.eval()

df = pd.read_csv(os.path.join(BASE_DIR,"cicids_adversarial_detector_dataset.csv"))

X = df.drop(columns=[
    "true_label","original_prediction","adversarial_prediction",
    "epsilon","attack_success","is_adversarial"
]).values.astype("float32")

y_true_attack = df["true_label"].values
is_adv = df["is_adversarial"].values

X_tensor = torch.tensor(X)

ids_preds = torch.argmax(ids_model(X_tensor), dim=1).numpy()

ids_accuracy = (ids_preds == y_true_attack).mean()*100
print("IDS Accuracy under attack:", ids_accuracy)

detector_preds = torch.argmax(detector(X_tensor), dim=1).numpy()

final_correct = 0

for i in range(len(X)):
    if detector_preds[i] == 1:  # detected adversarial
        final_correct += 1      # protected
    else:
        if ids_preds[i] == y_true_attack[i]:
            final_correct += 1

combined_accuracy = final_correct / len(X) * 100
print("Combined System Accuracy:", combined_accuracy)

attack_samples = (is_adv == 1)

ids_fail = (ids_preds != y_true_attack) & attack_samples
detected = (detector_preds == 1) & attack_samples

attack_samples = (is_adv == 1)

# IDS mistakes ONLY on adversarial samples
ids_fail = (ids_preds != y_true_attack) & attack_samples

# detector catches adversarial samples
detected_adv = (detector_preds == 1) & attack_samples

# correctly intercepted attacks = fooled IDS AND detected
intercepted = ids_fail & detected_adv

protection_rate = intercepted.sum() / ids_fail.sum() * 100

print("Adversarial Protection Rate:", protection_rate)
print("Total attacks:", attack_samples.sum())
print("Successful attacks on IDS:", ids_fail.sum())
print("Intercepted by detector:", intercepted.sum())

