import numpy as np

# W1 is a 2x3 weight matrix.
# Each ROW defines one output neuron.
W1 = np.array([[1, 2, 3],
               [4, 5, 6]])

# x1 is a 3-element input vector.
# It feeds all 3 inputs into each output neuron.
x1 = np.array([10, 20, 30])

# b1 is a 2-element bias vector.
# One bias per output neuron.
b1 = np.array([0.5, -1.0])

# z1 = W1 @ x1 + b1 performs:
# For output neuron 0:
#   (1*10) + (2*20) + (3*30) + 0.5
# For output neuron 1:
#   (4*10) + (5*20) + (6*30) - 1.0
z1 = W1 @ x1 + b1

print("z1 =>")
print(z1)