import math
import matplotlib.pyplot as plt
import numpy as np

def y(x):
    return 1/(1 + math.exp(-x)) # Задана функція

N = int(input('Input N: ')) # Отримння n з консолі
step = 1/N

x_min = -10 # Визначено проміжок для побудови фунції   
x_max = 10

# Оголошення змінних для збереження значень функції
x_array = np.arange(x_min, x_max, step) # Виправлено
y_array = [y(val) for val in x_array]

# Оголошення заданих векторів
a = np.array([0.8, 1.2, -2.1, 0.45]) 
b = np.array([0, -0.45, 0.21, 1.3])

# Оголошення заданих матриць  
w1 = np.array([           
    [0.23, 0.1, -1.2, 0.33],
    [0.6, 0.1, 0.1, 0.7],
    [0.3, -0.1, -0.43, 0.9],
    [0.83, -0.13, 0.16, 0.12]
    ], )

w2 = np.array([
    [-0.1, 0, 0.2, 0.7],
    [0.2, -0.61, -0.21, 0.17],
    [-0.3, 0.1, 0.3, 0.19],
    [0.8, 0.3, 0.6, -0.2]
])

# Виконнання обчислень з векторами та матрицями
c = a + b
c1 = np.dot(a, b)
c2 = np.dot(a, w1)
c3 = np.dot(b, w2)
c4 = np.dot(w1, w2)
w2t = w2.T

# Вивід у консоль результатів обчислень
print('Вектор а:', a)
print('Вектор b:', b)
print('Матриця w1:\n', w1)
print('Матриця w2:\n', w2)
print('Поелементно a + b = ', c)
print('a + b = ', c1)
print("a * w1 = ", c2)
print("b * w2 = ", c3)
print("w1 * w2 = \n", c4)
print('Транспонована w2: \n', w2t)

# Побудова графіку функції
plt.plot(x_array, y_array)
plt.xlabel('x')
plt.ylabel('y')
plt.show()

