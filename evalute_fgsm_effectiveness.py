import pandas as pd

df = pd.read_csv("cicids_fgsm_adversarial_dataset.csv")

print("Total samples:", len(df))
print(df.head())
success_rate = df["attack_success"].mean() * 100
print(f"\nOverall Attack Success Rate: {success_rate:.2f}%")

eps_success = df.groupby("epsilon")["attack_success"].mean() * 100
print("\nSuccess Rate per Epsilon:")
print(eps_success)

label_map = dict(enumerate([
    'Benign','Bot','DDoS','DoS GoldenEye','DoS Hulk','DoS Slowhttptest',
    'DoS slowloris','FTP-Patator','Heartbleed','Infiltration',
    'PortScan','SSH-Patator','Web Brute Force','Web SQL Injection','Web XSS'
]))

df["true_label_name"] = df["true_label"].map(label_map)

class_vulnerability = df.groupby("true_label_name")["attack_success"].mean()*100
print("\nVulnerability by Attack Type:")
print(class_vulnerability.sort_values(ascending=False))

import matplotlib.pyplot as plt

eps_success.plot(kind="bar")
plt.title("FGSM Success Rate vs Epsilon")
plt.ylabel("Attack Success %")
plt.xlabel("Epsilon")
plt.show()
