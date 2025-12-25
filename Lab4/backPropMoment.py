import numpy as np
import matplotlib.pyplot as plt

def Sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def BackPropMmt(W1, W2, X, D):
    alpha = 0.9
    beta  = 0.9
    mmt1 = np.zeros_like(W1)
    mmt2 = np.zeros_like(W2)

    N = 4
    for k in range(N):
        x = X[k, :].T
        d = D[k]

        v1 = np.matmul(W1, x)
        y1 = Sigmoid(v1)
        v  = np.matmul(W2, y1)
        y  = Sigmoid(v)

        e = d - y
        delta = y*(1-y) * e
        
        e1 = np.matmul(W2.T, delta)
        delta1 = y1*(1-y1) * e1
        
        dW1  = (alpha*delta1).reshape(4, 1) * x.reshape(1, 3)
        mmt1 = dW1 + beta*mmt1
        W1   = W1 + mmt1

        dW2  = alpha * delta * y1
        mmt2 = dW2 + beta*mmt2
        W2   = W2 + mmt2

    return W1, W2

def TestBackpropMmt():
    X = np.array([[0, 0, 1],
                  [0, 1, 1],
                  [1, 0, 1],
                  [1, 1, 1]])
    D = np.array([[0],
                  [1],
                  [1],
                  [0]])
    W1 = 2*np.random.random((4, 3)) - 1
    W2 = 2*np.random.random((1, 4)) - 1
    
    E = np.zeros(700)
    for _epoch in range(700):
        W1, W2 = BackPropMmt(W1, W2, X, D)
        
        es1 = 0
        N = 4
        for k in range(N):
            x = X[k, :].T
            d = D[k]
            v1 = np.matmul(W1, x)
            y1 = Sigmoid(v1)
            v = np.matmul(W2, y1)
            y = Sigmoid(v)
            es1 = es1 + (d - y)**2

        E[_epoch] = es1 / N


    N = 4
    for k in range(N):
        x  = X[k, :].T
        v1 = np.matmul(W1, x)
        y1 = Sigmoid(v1)
        v  = np.matmul(W2, y1)
        y  = Sigmoid(v)
        print(y)
        
    C,= plt.plot(E, 'r')
    plt.xlabel('Epoch')
    plt.ylabel('Average of Training error')
    plt.legend([C], ["Beta = 0.9"])
    plt.show()

TestBackpropMmt()
