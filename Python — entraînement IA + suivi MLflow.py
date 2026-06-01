############################################################
# MLFLOW + SUIVI MODELES IA EPIDEMIOLOGIE
############################################################

import mlflow
import mlflow.keras
import numpy as np
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

############################################################
# CHARGEMENT DONNEES
############################################################

data = pd.read_csv("training_data.csv")

X_data = data[
    ["temperature","precipitation","humidity"]
]

y_data = data["cas"]

scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X_data)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y_data,
    test_size=0.2,
    random_state=42
)

############################################################
# CONSTRUCTION MODELE
############################################################

model = Sequential()

model.add(
    Dense(
        64,
        activation="relu",
        input_shape=(X_train.shape[1],)
    )
)

model.add(Dense(32, activation="relu"))
model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

############################################################
# MLFLOW CONFIG
############################################################

mlflow.set_tracking_uri(
    "http://localhost:5000"
)

mlflow.set_experiment(
    "prediction_epidemie"
)

############################################################
# ENTRAINEMENT + LOGGING
############################################################

with mlflow.start_run():

    epochs = 30
    batch_size = 16

    mlflow.log_param(
        "epochs",
        epochs
    )

    mlflow.log_param(
        "batch_size",
        batch_size
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2
    )

    loss = model.evaluate(
        X_test,
        y_test
    )

    mlflow.log_metric(
        "loss",
        loss
    )

    mlflow.keras.log_model(
        model,
        "model"
    )

    model.save(
        "models/epidemie_model.h5"
    )

############################################################
# REGISTRE MODELE
############################################################

client = mlflow.tracking.MlflowClient()

model_version = client.create_registered_model(
    "EpidemiePredict"
)

print("Modele enregistre :", model_version)