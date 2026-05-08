"""
train.py - Decision Tree ML Model Training
Dataset: Hardware sensor data (E, H, S, P, T features)
Target: 0 = Normal, 1 = Abnormal
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
import os

# ─────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────
print("=" * 50)
print("  HARDWARE ANOMALY DETECTION - TRAINING")
print("=" * 50)

# Dataset path - update this if needed
DATASET_PATH = "data.csv"

if not os.path.exists(DATASET_PATH):
    print(f"[ERROR] Dataset not found at: {DATASET_PATH}")
    print("  → Please place your CSV file as 'data.csv' in the same folder.")
    exit(1)

df = pd.read_csv(DATASET_PATH)

# Strip whitespace from column names (safety)
df.columns = df.columns.str.strip()

print(f"\n[1] Dataset Loaded Successfully")
print(f"    Total Samples : {len(df)}")
print(f"    Features      : {list(df.columns[:-1])}")
print(f"    Label Column  : {df.columns[-1]}")

# ─────────────────────────────────────────
# 2. PREPARE FEATURES & LABELS
# ─────────────────────────────────────────
feature_cols = ['E', 'H', 'S', 'P', 'T']
label_col = 'lable'

X = df[feature_cols].values
y = df[label_col].values

print(f"\n[2] Label Distribution")
normal_count   = sum(y == 0)
abnormal_count = sum(y == 1)
print(f"    Normal   (0) : {normal_count} samples")
print(f"    Abnormal (1) : {abnormal_count} samples")

# ─────────────────────────────────────────
# 3. TRAIN / TEST SPLIT
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n[3] Train/Test Split (80/20)")
print(f"    Training Samples : {len(X_train)}")
print(f"    Testing Samples  : {len(X_test)}")

# ─────────────────────────────────────────
# 4. TRAIN DECISION TREE MODEL
# ─────────────────────────────────────────
print("\n[4] Training Decision Tree Classifier...")

model = DecisionTreeClassifier(
    criterion='gini',        # Gini impurity for splits
    max_depth=5,             # Prevent overfitting
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

model.fit(X_train, y_train)
print("    ✓ Model Training Complete!")

# ─────────────────────────────────────────
# 5. EVALUATE MODEL
# ─────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n[5] Model Evaluation Results")
print(f"    Accuracy : {accuracy * 100:.2f}%")
print()
print("    Classification Report:")
print("    " + "-" * 40)
report = classification_report(y_test, y_pred, 
                                target_names=["Normal", "Abnormal"])
for line in report.split('\n'):
    print("    " + line)

print("    Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"    [[TN={cm[0][0]}  FP={cm[0][1]}]]")
print(f"    [[FN={cm[1][0]}  TP={cm[1][1]}]]")

# Feature importance
print("\n    Feature Importances (Decision Tree):")
for feat, imp in zip(feature_cols, model.feature_importances_):
    bar = "█" * int(imp * 30)
    print(f"    {feat} : {bar} {imp:.4f}")

# ─────────────────────────────────────────
# 6. SAVE MODEL
# ─────────────────────────────────────────
MODEL_PATH = "dt_model.pkl"
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print(f"\n[6] Model Saved → '{MODEL_PATH}'")
print("\n" + "=" * 50)
print("  TRAINING COMPLETE! Now run: python app.py")
print("=" * 50)
