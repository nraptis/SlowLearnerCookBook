import numpy as np

matrix_a = [[0, 1, 1],
            [2, 1, 2]]
matrix_b = [[4, 2],
            [3, 5],
            [2, 4]]
array_a = np.array(matrix_a, np.int32)
array_b = np.array(matrix_b, np.int32)

# [0 * 4 + 1 * 3 + 1 * 2] [0 * 2 + 1 * 5 + 1 * 4]
# [2 * 4 + 1 * 3 + 2 * 2] [2 * 2 + 1 * 5 + 2 * 4]
shape_a_b = array_a @ array_b
print("shape_a_b =>")
for row in shape_a_b.tolist():
    print("\t" + str(row))

shape_b_a = array_b @ array_a
print("shape_b_a =>")
for row in shape_b_a.tolist():
    print("\t" + str(row))

shape_a_alt = np.zeros((len(matrix_a), len(matrix_b[1])), np.int32)
for row_a in range(array_a.shape[0]):
    for col_b in range(array_b.shape[1]):
        sum = 0
        for col_a in range(array_a.shape[1]):
            sum +=  array_a[row_a][col_a] * array_b[col_a][col_b]
        shape_a_alt[row_a][col_b] = sum

print("shape_a_alt =>")
for row in shape_a_alt.tolist():
    print("\t" + str(row))
            

shape_b_alt = np.zeros((len(matrix_b), len(matrix_a[1])), np.int32)
for row_b in range(array_b.shape[0]):
    for col_a in range(array_a.shape[1]):
        sum = 0
        for col_b in range(array_b.shape[1]):
            sum +=  array_b[row_b][col_b] * array_a[col_b][col_a]
        shape_b_alt[row_b][col_a] = sum

print("shape_b_alt =>")
for row in shape_b_alt.tolist():
    print("\t" + str(row))