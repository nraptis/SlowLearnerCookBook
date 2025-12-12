import numpy as np

# W2 is now a 2x4 weight matrix.
# Reason: x2 now has 4 input features, so each output neuron
#         needs 4 corresponding weights.
#
# Row 0 -> weights for output neuron 0
# Row 1 -> weights for output neuron 1
W2 = np.array([
    [1, 2, 3, 7],   # <-- new 4th weight "7" for the new x2 feature
    [4, 5, 6, -2]   # <-- new 4th weight "-2" for the new x2 feature
])

# x2 is a 4-element input vector.
# The new 4th element is 40,
# which requires the new 4th column in W2.
x2 = np.array([10, 20, 30, 40])

# b2 is the bias vector for the 2 output neurons.
b2 = np.array([0.5, -1.0])

# z2 = W2 @ x2 + b2 performs:
#
# For output neuron 0 (row 0 of W2):
#   (1 * 10)  + (2 * 20)  + (3 * 30)  + (7 * 40)  + 0.5
#      10     +     40    +     90    +    280    + 0.5
#
# For output neuron 1 (row 1 of W2):
#   (4 * 10)  + (5 * 20)  + (6 * 30)  + (-2 * 40) + (-1.0)
#       40    +    100    +    180    +    -80    +  (-1.0)
#
# The shape of z2 is (2,), one value per output neuron.
z2 = W2 @ x2 + b2

print("z2 =>")
print(z2)