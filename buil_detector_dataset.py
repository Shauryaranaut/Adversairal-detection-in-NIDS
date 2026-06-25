import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

adv_path = os.path.join(BASE_DIR, "cicids_fgsm_adversarial_dataset.csv")
adv = pd.read_csv(adv_path)

adv["is_adversarial"] = 1
print("Adversarial samples:", adv.shape)

import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

checkpoint = torch.load(os.path.join(BASE_DIR,"cicids_ids_model.pth"),
                        map_location="cpu",
                        weights_only=False)

scaler = checkpoint["scaler"]
le = checkpoint["label_encoder"]

folder = os.path.join(BASE_DIR, "cicids2017")

dfs=[]
for root, dirs, files in os.walk(folder):
    for f in files:
        if f.endswith(".parquet"):
            dfs.append(pd.read_parquet(os.path.join(root,f)))

data = pd.concat(dfs, ignore_index=True)

samples_per_class = 20000
balanced=[]

for label in data['Label'].unique():
    subset = data[data['Label']==label]
    balanced.append(subset.sample(min(len(subset),samples_per_class), random_state=42))

data = pd.concat(balanced).reset_index(drop=True)

data.columns=data.columns.str.strip()
data.replace([np.inf,-np.inf],np.nan,inplace=True)
data.dropna(inplace=True)
data.drop_duplicates(inplace=True)

y = le.transform(data['Label'])
X = data.drop('Label',axis=1).astype('float32')

X_scaled = scaler.transform(X)

_, X_test, _, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
clean = pd.DataFrame(X_test, columns=X.columns)

clean["true_label"] = y_test
clean["original_prediction"] = y_test
clean["adversarial_prediction"] = y_test
clean["epsilon"] = 0.0
clean["attack_success"] = 0
clean["is_adversarial"] = 0

print("Clean samples:", clean.shape)

detector_df = pd.concat([clean, adv], ignore_index=True)
detector_df = detector_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(detector_df["is_adversarial"].value_counts())

out_path = os.path.join(BASE_DIR,"cicids_adversarial_detector_dataset.csv")
detector_df.to_csv(out_path,index=False)

print("Saved:", detector_df.shape)
