import copy
import pickle
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from model import ChurnNet

BASE = Path(__file__).parent
SEED = 42
torch.manual_seed(SEED)

df = pd.read_csv(BASE / "Churn_Modelling.csv")
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

label_encoder_gender = LabelEncoder()
df["Gender"] = label_encoder_gender.fit_transform(df["Gender"])

onehot_geo = OneHotEncoder(sparse_output=False)
geo = pd.DataFrame(
    onehot_geo.fit_transform(df[["Geography"]]),
    columns=onehot_geo.get_feature_names_out(["Geography"]),
)
df = pd.concat([df.drop(columns=["Geography"]), geo], axis=1)

X = df.drop(columns=["Exited"])
y = df["Exited"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train
)

# Scaler is fit on the training portion only, so validation and test data never leak into it
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)


def to_tensors(features, target):
    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(target.to_numpy(), dtype=torch.float32).unsqueeze(1),
    )


Xt, yt = to_tensors(X_tr_s, y_tr)
Xv, yv = to_tensors(X_val_s, y_val)
Xs, _ = to_tensors(X_test_s, y_test)
loader = DataLoader(TensorDataset(Xt, yt), batch_size=32, shuffle=True)

model = ChurnNet(in_features=Xt.shape[1])
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

best_loss, best_state, patience, wait = float("inf"), None, 10, 0
for epoch in range(1, 101):
    model.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        criterion(model(xb), yb).backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(Xv), yv).item()
    print(f"epoch {epoch:3d}  val_loss {val_loss:.4f}")

    # Early stopping: keep the weights from the best validation epoch
    if val_loss < best_loss:
        best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
    else:
        wait += 1
        if wait >= patience:
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    probs = model(Xs).squeeze(1).numpy()
print("\nTest ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
print(classification_report(y_test, (probs >= 0.5).astype(int)))

torch.save(model.state_dict(), BASE / "model.pth")
for name, obj in [
    ("labelencoder_gender.pkl", label_encoder_gender),
    ("onehotencoder_geography.pkl", onehot_geo),
    ("scaler.pkl", scaler),
]:
    with open(BASE / name, "wb") as f:
        pickle.dump(obj, f)
print("Saved model.pth and preprocessing artifacts")
