import pickle
from pathlib import Path

import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

BASE = Path(__file__).parent
SEED = 42
tf.keras.utils.set_random_seed(SEED)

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

# Scaler is fit on the training split only, so test data never leaks into it
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_s.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)
tensorboard = tf.keras.callbacks.TensorBoard(log_dir=str(BASE / "logs"))

model.fit(
    X_train_s, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop, tensorboard],
    verbose=2,
)

probs = model.predict(X_test_s, verbose=0).ravel()
print("\nTest ROC-AUC:", round(roc_auc_score(y_test, probs), 4))
print(classification_report(y_test, (probs >= 0.5).astype(int)))

model.save(BASE / "model.h5")
for name, obj in [
    ("label_encoder_gender.pkl", label_encoder_gender),
    ("onehotencoder_geography.pkl", onehot_geo),
    ("standard_scaler.pkl", scaler),
]:
    with open(BASE / name, "wb") as f:
        pickle.dump(obj, f)
print("Saved model.h5 and preprocessing artifacts")
