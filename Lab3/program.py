import numpy as np
import matplotlib.pyplot as plt

def Sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def DeltaSGD(W, X, D):
    alpha = 0.9
    N = 4
    for k in range(N):
        x = X[k, :].T
        d = D[k]
        v = np.matmul(W, x)
        y = Sigmoid(v)
        e = d - y
        delta = y * (1 - y) * e
        dw = alpha * delta * x
        W[0][0] = W[0][0] + dw[0]
        W[0][1] = W[0][1] + dw[1]
        W[0][2] = W[0][2] + dw[2]
    return W

def DeltaBatch(W, X, D):
    alpha = 0.9
    dwsum = np.zeros(3)
    N = 4
    for k in range(N):
        x = X[k, :].T
        d = D[k]
        v = np.matmul(W, x)
        y = Sigmoid(v)
        e = d - y
        delta = y * (1 - y) * e
        dw = alpha * delta * x
        dwsum = dwsum + dw
    dwavg = dwsum / N
    W[0][0] = W[0][0] + dwavg[0]
    W[0][1] = W[0][1] + dwavg[1]
    W[0][2] = W[0][2] + dwavg[2]
    return W   
  
def check_accuracy(X,D,W):
    relative_accuracy_sum = 0
    N = 4  
    for k in range(N):
        x = X[k, :].T
        d = D[k]  
        v = np.matmul(W, x)
        y = Sigmoid(v) 
        
        if d != 0:
            relative_accuracy = abs(y / d) 
        else:
            relative_accuracy = 1 if abs(y) < 0.1 else 0  
        
        relative_accuracy_sum += relative_accuracy
    average_accuracy = (relative_accuracy_sum / N) * 100
    return average_accuracy
        
def ComparsionSGDvsBatch():
    X = np.array([[0, 0, 1],
                  [0, 1, 1],
                  [1, 0, 1],
                  [1, 1, 1]])
    D = np.array([[0],
                  [0],
                  [1],
                  [1]])
    e = 1000
    E1 = np.zeros(e)
    E2 = np.zeros(e)
    W1 = 2 * np.random.random((1, 3)) - 1
    W2 = np.array(W1)
    for epoch in range(e):
        W1 = DeltaSGD(W1, X, D)
        W2 = DeltaBatch(W2, X, D)
        es1 = 0
        es2 = 0
        N = 4
        for k in range(N):
            x = X[k, :].T
            d = D[k]
            v1 = np.matmul(W1, x)
            y1 = Sigmoid(v1)
            es1 = es1 + (d - y1)**2
            
            v2 = np.matmul(W2, x)
            y2 = Sigmoid(v2)
            es2 = es2 + (d - y2)**2
            
            E1[epoch] = es1 / N
            E2[epoch] = es2 / N
    print(E1[-1], E2[-1])
    SGD, = plt.plot(E1, 'r')
    Batch, = plt.plot(E2, 'b:')    
    plt.xlabel("Epoch")
    plt.ylabel("Avarage of Training Error")
    plt.legend([SGD, Batch], ['SGD', 'Batch'])
    plt.show()
    
    print(f" Average accuracy SGD:{check_accuracy(X,D,W1)}")
    print(f" Average accuracy Batch:{check_accuracy(X,D,W2)}")
    
ComparsionSGDvsBatch()


