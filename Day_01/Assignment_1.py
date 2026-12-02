import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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

print(df)

# normalize the data
experience = df["experience"].values / 6
gpa = df["gpa"].values / 10

# combine imputs with weighted output

z = (0.6 * experience + 0.4 * gpa)
print(z)

#Linear Activation Function
def linear(x):  #x is node value
    return x

#Sigmoid Activation Function
def sigmoid(x):
    return 1/(1+np.exp(-x))

#TanH Activation Function
def tanh(x):
    return np.tanh(x)

#ReLU Activation Function
def relu(x):
    return np.maximum(0,x)


# ----------------------------------
# 4. Apply Activation Functions
# ----------------------------------

df["linear"] = linear(z)

df["sigmoid"] = sigmoid(z)

df["tanh"] = tanh(z)

df["relu"] = relu(z)

print("\nActivation Function Outputs")
print(df.round(3))

# ----------------------------------
# 5. Convert Outputs into Predictions
# ----------------------------------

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

print("\nPredictions")
print(df.round(3))




# ----------------------------------
# 6. Plot Activation Outputs
# ----------------------------------

df["z"] = z

# Sort by weighted input
df_sorted = df.sort_values("z")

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

    # Activation output
    axis.plot(
        x,
        df_sorted[column].values,
        marker="o",
        label="Activation Output"
    )

    # Actual interview result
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

# # ----------------------------------
# # 7. Plot Complete Activation Curves
# # ----------------------------------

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