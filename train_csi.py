import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

CSV_PATH = r"D:\esp_csi_lab\csi_dataset.csv"
df = pd.read_csv(CSV_PATH)

amp_cols = [c for c in df.columns if c.startswith("amp_")]
X = df[["rssi"] + amp_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
y = df["label"].astype(str)

active_cols = ["rssi"] + [c for c in amp_cols if X[c].std() > 1e-6]
X = X[active_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42,
)
clf.fit(X_train, y_train)

preds = clf.predict(X_test)
print(f"Active features: {len(active_cols)} | Accuracy: {accuracy_score(y_test, preds):.4f}")
print("\nLabels:", list(clf.classes_))
print("Confusion Matrix:\n", confusion_matrix(y_test, preds, labels=clf.classes_))
print("\nReport:\n", classification_report(y_test, preds, digits=4))
