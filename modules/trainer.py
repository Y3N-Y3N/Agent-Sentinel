
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import sys

from modules.model import IntrusionDetector

df = pd.read_csv("UNSW_NB15_training-set.csv")

if len(sys.argv) < 2:
    print("Usage: python trainer.py <epochs>")
    sys.exit()

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using NVIDIA GPU:", torch.cuda.get_device_name(0))

elif hasattr(torch, "xpu") and torch.xpu.is_available():
    device = torch.device("xpu")
    print("Using Intel GPU:", torch.xpu.get_device_name(0))

elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Silicon GPU")
else:
    device = torch.device("cpu")
    print("No supported GPU found. Using CPU.")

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

for i, column in enumerate(preprocessor.feature_names_in_):
    print(f"{i + 1}. {column}")

print("\nTotal input features:", len(preprocessor.feature_names_in_))
print("Processed input dimensions:", X_train.shape[1])

# Convert sparse matrices to dense arrays if necessary
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

if hasattr(X_val, "toarray"):
    X_val = X_val.toarray()

# Convert to float32 NumPy arrays
X_train = np.asarray(X_train, dtype=np.float32)
X_val = np.asarray(X_val, dtype=np.float32)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)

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

epochs = int(sys.argv[1])
# Train network
for epoch in range(epochs):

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
        f"Epoch {epoch + 1}/epochs "
        f"| Loss: {total_loss / len(train_loader):.4f} "
        f"| Validation accuracy: {accuracy:.4f}"
    )


# save model checkpoint 
torch.save(model.state_dict(), "intrusion_model.pth")

joblib.dump(preprocessor, "preprocessor.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("Training complete.")
