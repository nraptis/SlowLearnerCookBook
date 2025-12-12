import numpy as np

# W3 is now a 3x3 weight matrix.
# Reason: we still have 3 input features, but now 3 output neurons.
# So we need 3 rows (one per output neuron) and 3 columns (one per input feature).
W3 = np.array([
    [1,  2,  3],    # weights for output neuron 0
    [4,  5,  6],    # weights for output neuron 1
    [7,  8,  9]     # weights for output neuron 2 (the new one)
])

# x3 is the same 3-element input vector as before.
# These 3 values feed into all 3 output neurons.
x3 = np.array([10, 20, 30])

# b3 is now a 3-element bias vector.
# One bias value per output neuron.
b3 = np.array([0.5, -1.0, 2.0])

# z3 = W3 @ x3 + b3 performs:
#
# Output neuron 0:
#   (1*10) + (2*20) + (3*30) + 0.5
#      10  +   40   +   90   + 0.5
#
# Output neuron 1:
#   (4*10) + (5*20) + (6*30) - 1.0
#      40  +  100   +  180   - 1.0
#
# Output neuron 2 (new):
#   (7*10) + (8*20) + (9*30) + 2.0
#      70  +  160   +  270   + 2.0
#
# The result z3 has shape (3,), one value per output neuron.
z3 = W3 @ x3 + b3

print("z3 =>")
print(z3)