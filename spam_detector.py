# ============================================
# SMS Spam Detection using TensorFlow
# Internship Project - Week 3
# ============================================

# -------- Import Libraries --------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# -------- Load Dataset --------
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only required columns
df = df[["v1", "v2"]]
df.columns = ["label", "message"]

# Convert labels to numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

print("\nDataset Head:")
print(df.head())

# -------- Exploratory Data Analysis (EDA) --------
plt.figure(figsize=(5, 4))
sns.countplot(x="label", data=df)
plt.xticks([0, 1], ["Ham", "Spam"])
plt.title("Spam vs Ham Distribution")
plt.show()

# -------- Train-Test Split --------
X_train, X_test, y_train, y_test = train_test_split(
    df["message"].values,
    df["label"].values,
    test_size=0.2,
    random_state=42
)

# -------- Text Vectorization --------
vectorizer = layers.TextVectorization(
    max_tokens=1000,
    output_mode="int",
    output_sequence_length=50
)

vectorizer.adapt(X_train)

# -------- Build Model --------
model = models.Sequential([
    vectorizer,
    layers.Embedding(1000, 16),
    layers.GlobalAveragePooling1D(),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

# -------- Compile Model --------
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -------- Train Model --------
print("\nTraining model...\n")
model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=2
)

# -------- Evaluate Model --------
loss, accuracy = model.evaluate(X_test, y_test)
print("\nModel Accuracy:", accuracy)

# -------- Test Custom SMS --------
test_sms = ["Congratulations! You won a free prize"]
prediction = model.predict(test_sms)

print("\nTest Message Prediction:")
print("Spam" if prediction[0][0] > 0.5 else "Ham")
