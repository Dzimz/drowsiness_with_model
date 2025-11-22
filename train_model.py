import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# ---------- 1. Load & clean the CSV ----------

# Your CSV rows look like:
# 17-11-2025 21:22:33,42,47,16,Normal
# and the first row is "Timestamp,Condition" (wrong header)
#
# So we force correct column names:
df = pd.read_csv(
    "database.csv",
    header=0,   # first row is header, but we'll overwrite the names
    names=["Timestamp", "EyeLeftRatio", "EyeRightRatio", "MouthRatio", "Condition"],
)

# Drop any row where Condition is missing
df = df.dropna(subset=["Condition"])

# Convert ratios to numeric (in case of stray spaces/strings)
for col in ["EyeLeftRatio", "EyeRightRatio", "MouthRatio"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop rows where any ratio is NaN
df = df.dropna(subset=["EyeLeftRatio", "EyeRightRatio", "MouthRatio"])

print("Class counts BEFORE filtering:")
print(df["Condition"].value_counts(), "\n")

# ---------- 2. Handle tiny classes (the error you saw) ----------

counts = df["Condition"].value_counts()
valid_labels = counts[counts >= 2].index  # keep only labels with ≥2 samples

df = df[df["Condition"].isin(valid_labels)]

print("Class counts AFTER filtering (must all be ≥ 2):")
print(df["Condition"].value_counts(), "\n")

# We still need at least 2 different classes to train a classifier
if df["Condition"].nunique() < 2:
    raise ValueError(
        "Not enough data per class.\n"
        "You need at least 2 samples for at least TWO different labels "
        "(e.g. Normal + Sleep, or Normal + Yawn).\n"
        f"Current label counts:\n{df['Condition'].value_counts()}"
    )

# ---------- 3. Split features / labels ----------

X = df[["EyeLeftRatio", "EyeRightRatio", "MouthRatio"]]
y = df["Condition"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,  # now safe, every class has ≥2 samples
)

# ---------- 4. Train model ----------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# ---------- 5. Evaluate ----------

y_pred = model.predict(X_test)
print("Classification report:\n")
print(classification_report(y_test, y_pred))

# ---------- 6. Save model ----------

joblib.dump(model, "drowsiness_model.pkl")
print("Model saved as drowsiness_model.pkl")
