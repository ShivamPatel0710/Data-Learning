
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay


# --------------------------------------------------
# 1. Create the Dataset
# --------------------------------------------------

data = {
    "experience": [
        0.5, 1.0, 2.0, 3.0, 0.0,
        4.0, 1.5, 5.0, 2.5, 3.5,
        0.8, 6.0, 1.2, 4.5, 2.2,
        3.2, 5.5, 0.3, 4.2, 1.8
    ],

    "gpa": [
        6.2, 7.1, 8.0, 7.5, 5.8,
        8.5, 6.8, 7.9, 6.5, 9.0,
        8.2, 7.0, 5.5, 8.8, 7.8,
        6.9, 9.2, 7.4, 6.3, 8.6
    ],

    "interview": [
        0, 0, 1, 1, 0,
        1, 0, 1, 0, 1,
        0, 1, 0, 1, 1,
        0, 1, 0, 1, 1
    ]
}

df = pd.DataFrame(data)

print("Original Dataset")
print(df)


# --------------------------------------------------
# 2. Normalize the Data
# --------------------------------------------------

experience = df["experience"].values / 6
gpa = df["gpa"].values / 10

# Combine inputs using weights

z = (0.6 * experience + 0.4 * gpa)

print("\nWeighted Input (z)")
print(np.round(z, 3))


# --------------------------------------------------
# 3. MP Neuron Implementation
# --------------------------------------------------

def mp_neuron(z, threshold=0.5):
    return (np.asarray(z) >= threshold).astype(int)


# Apply MP Neuron

df["mp_prediction"] = mp_neuron(z)

print("\nMP Neuron Predictions")
print(df[["experience", "gpa", "interview", "mp_prediction"]])


# --------------------------------------------------
# 4. Activation Functions
# --------------------------------------------------

# Linear Activation Function

def linear(x):
    return x


# Sigmoid Activation Function

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# TanH Activation Function

def tanh(x):
    return np.tanh(x)


# ReLU Activation Function

def relu(x):
    return np.maximum(0, x)


# --------------------------------------------------
# 5. Apply Activation Functions
# --------------------------------------------------

df["linear"] = linear(z)

df["sigmoid"] = sigmoid(z)

df["tanh"] = tanh(z)

df["relu"] = relu(z)

print("\nActivation Function Outputs")
print(df.round(3))


# --------------------------------------------------
# 6. Convert Activation Outputs into Predictions
# --------------------------------------------------

df["linear_prediction"] = (
    df["linear"] >= 0.5
).astype(int)

df["sigmoid_prediction"] = (
    df["sigmoid"] >= 0.5
).astype(int)

df["tanh_prediction"] = (
    df["tanh"] >= 0
).astype(int)

df["relu_prediction"] = (
    df["relu"] >= 0.5
).astype(int)

print("\nActivation Function Predictions")

print(
    df[
        [
            "interview",
            "linear_prediction",
            "sigmoid_prediction",
            "tanh_prediction",
            "relu_prediction",
            "mp_prediction"
        ]
    ]
)


# --------------------------------------------------
# 7. Evaluate MP Neuron
# --------------------------------------------------

y_actual = df["interview"]

y_predicted = df["mp_prediction"]

accuracy = accuracy_score(y_actual, y_predicted)

print("\nMP Neuron Evaluation")

print("Accuracy:", accuracy)

cm = confusion_matrix(
    y_actual,
    y_predicted,
    labels=[0, 1]
)

print("\nConfusion Matrix")
print(cm)


# --------------------------------------------------
# 8. Plot MP Neuron Predictions
# --------------------------------------------------


df["z"] = z

df_sorted = df.sort_values("experience")

x_actual = df_sorted["experience"].values
y_actual = df_sorted["interview"].values
y_predicted = df_sorted["mp_prediction"].values

plt.figure(figsize=(10, 5))

# Actual results
plt.scatter(
    x_actual - 0.05,
    y_actual,
    label="Actual Interview Result",
    marker="x",
    s=80
)

# Predicted results
plt.scatter(
    x_actual + 0.05,
    y_predicted,
    label="MP Neuron Prediction",
    marker="o",
    s=60
)

plt.xlabel("Experience")
plt.ylabel("Interview Result")

plt.title("MP Neuron: Actual vs Predicted")

plt.yticks([0, 1], ["Not Selected (0)", "Selected (1)"])

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# --------------------------------------------------
# 9. Plot Activation Outputs
# --------------------------------------------------

x = df_sorted["z"].values

actual = df_sorted["interview"].values

fig, ax = plt.subplots(2, 2, figsize=(12, 8))

activation_columns = [
    ("linear", "Linear Activation"),
    ("sigmoid", "Sigmoid Activation"),
    ("tanh", "TanH Activation"),
    ("relu", "ReLU Activation")
]

for axis, (column, title) in zip(ax.flat, activation_columns):

    # Activation Output

    axis.plot(
        x,
        df_sorted[column].values,
        marker="o",
        label="Activation Output"
    )

    # Actual Interview Result

    axis.scatter(
        x,
        actual,
        color="red",
        marker="x",
        label="Actual Interview",
        zorder=3
    )

    axis.set_title(title)

    axis.set_xlabel("Weighted Input (z)")

    axis.set_ylabel("Output")

    axis.grid(True)

    axis.legend()

plt.tight_layout()

plt.show()


# # --------------------------------------------------
# # 10. Plot Complete Activation Curves
# # --------------------------------------------------

# # Generate input values from -5 to 5

# x = np.linspace(-5, 5, 200)

# # Create 4 subplots

# fig, ax = plt.subplots(2, 2, figsize=(12, 8))


# # Linear Activation

# ax[0, 0].plot(x, linear(x))

# ax[0, 0].set_title("Linear Activation")


# # Sigmoid Activation

# ax[0, 1].plot(x, sigmoid(x))

# ax[0, 1].set_title("Sigmoid Activation")


# # TanH Activation

# ax[1, 0].plot(x, tanh(x))

# ax[1, 0].set_title("TanH Activation")


# # ReLU Activation

# ax[1, 1].plot(x, relu(x))

# ax[1, 1].set_title("ReLU Activation")


# # Format all subplots

# for axis in ax.flat:

#     axis.grid(True)

#     axis.set_xlabel("Input (z)")

#     axis.set_ylabel("Activation Output")


# plt.tight_layout()

# plt.show()


# --------------------------------------------------
# 11. Plot Confusion Matrix
# --------------------------------------------------

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Selected (0)", "Selected (1)"]
)

disp.plot()

plt.title("MP Neuron Confusion Matrix")

plt.tight_layout()

plt.show()
