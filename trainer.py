
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

from model import IntrusionDetector

df = pd.read_csv("UNSW_NB15_training-set.csv")

# separate inputs and labels
X = df.drop(
    columns=["id", "attack_cat", "label"],
    errors="ignore"
)

# Missing attack categories represent normal traffic
y = df["attack_cat"].fillna("Normal")


# Encode the attack categories.
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("Classes:", label_encoder.classes_)


# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Preprocess the features.
categorical = ["proto", "service", "state"]

numerical = [
    col for col in X_train.columns
    if col not in categorical
]

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numerical),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

X_train = preprocessor.fit_transform(X_train)
X_val = preprocessor.transform(X_val)


# Convert the data into tensors
X_train = torch.tensor(
    np.asarray(X_train, dtype=np.float32)
)

X_val = torch.tensor(
    np.asarray(X_val, dtype=np.float32)
)

y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)


# Make a dataloader
train_dataset = TensorDataset(X_train, y_train)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)


# Initialise neural network
model = IntrusionDetector(
    input_size=X_train.shape[1],
    num_classes=len(label_encoder.classes_)
)


# Define loss function
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Train network
for epoch in range(30):

    model.train()
    total_loss = 0

    for features, labels in train_loader:

        optimizer.zero_grad()

        logits = model(features)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()

    with torch.no_grad():
        val_logits = model(X_val)
        val_predictions = torch.argmax(val_logits, dim=1)

        accuracy = (
            val_predictions == y_val
        ).float().mean().item()

    print(
        f"Epoch {epoch + 1}/30 "
        f"| Loss: {total_loss / len(train_loader):.4f} "
        f"| Validation accuracy: {accuracy:.4f}"
    )


# save model checkpoint 
torch.save(model.state_dict(), "intrusion_model.pth")

import joblib

joblib.dump(preprocessor, "preprocessor.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("Training complete.")
