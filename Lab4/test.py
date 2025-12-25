import numpy as np

def Sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def NormalizeData(X):
    X_min = X.min(axis=0)  
    X_max = X.max(axis=0)  
    X_normalized = (X - X_min) / (X_max - X_min)
    return X_normalized

def BackProp(W1, W2, X, D):
    alpha = 0.9
    N = X.shape[0]
    for k in range(N):
        x = X[k, :].T
        d = D[k]
        v1 = np.matmul(W1, x)
        y1 = Sigmoid(v1)
        v = np.matmul(W2, y1)
        y = Sigmoid(v)
        
        e = d - y
        delta = e
        e1 = np.matmul(W2.T, delta)
        delta1 = y1 * (1 - y1) * e1

        dW1 = (alpha * delta1).reshape(4, 1) * x.reshape(1, X.shape[1])
        W1 = W1 + dW1
        dW2 = alpha * np.outer(delta, y1)
        W2 = W2 + dW2
    return W1, W2

def TestBackpropXOR():
    X = np.array([[62, 114, 294],
                  [58, 100, 248],
                  [55, 160, 289],
                  [71, 112, 150],
                  [44, 132, 341],
                  [34, 118, 210]])
    D = np.array([[0],
                  [1],
                  [0],
                  [1],
                  [0],
                  [1]])
    # Нормалізація даних
    X = NormalizeData(X)

    W1 = 2 * np.random.random((4, 3)) - 1
    W2 = 2 * np.random.random((1, 4)) - 1

    for _epoch in range(150):
        W1, W2 = BackProp(W1, W2, X, D)

    N = X.shape[0]
    for k in range(N):
        x = X[k, :].T
        v1 = np.matmul(W1, x)
        y1 = Sigmoid(v1)
        v = np.matmul(W2, y1)
        y = Sigmoid(v)
        print(y)

TestBackpropXOR()