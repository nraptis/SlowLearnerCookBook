import numpy as np

# W4: 2 output neurons, 3 input features
# Rows = output neurons, columns = input features
W4 = np.array([[1, 2, 3],
               [4, 5, 6]])      # shape (2, 3)

# x4: a batch of 4 samples, each with 3 input features
x4 = np.array([[10, 20, 30],    # sample 0
               [20, 30, 40],    # sample 1
               [30, 40, 50],    # sample 2
               [50, 60, 70]])   # sample 3
# shape (4, 3)

# b4: bias for 2 output neurons
b4 = np.array([0.5, -1.0])      # shape (2,)

# Correct math for batching:
# We multiply the batch matrix by W4.T, NOT W4.
#
# shapes:
#   x4:     (4, 3)   ← 4 samples, 3 features each
#   W4.T:   (3, 2)   ← transpose so features match
# ----------------------------
#   x4 @ W4.T → (4, 2)  ← 4 samples, 2 output neurons
#
# Adding b4 (shape (2,)) broadcasts across the 4 rows.
#
# Final z4 shape: (4, 2)
z4 = x4 @ W4.T + b4

print("z4 =>")
print(z4)