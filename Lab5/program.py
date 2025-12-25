import numpy as np
import tkinter as tk

# Sigmoid activation function
def Sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

# Softmax activation function
def Softmax(x):
    x = np.subtract(x, np.max(x))  # prevent overflow
    ex = np.exp(x)
    return ex / np.sum(ex)

# MultiClass training function
def MultiClass(W1, W2, X, D):
    alpha = 0.9
    N = X.shape[2]  # Number of samples
    for k in range(N):
        x = np.reshape(X[:, :, k], (25, 1)) 
        d = np.reshape(D[k, :], (5, 1))   
           
        v1 = np.matmul(W1, x)                
        y1 = Sigmoid(v1)                     
        v = np.matmul(W2, y1)                
        y = Softmax(v)
                               
        e = d - y                            
        delta = e
                                    
        e1 = np.matmul(W2.T, delta)
        delta1 = y1 * (1 - y1) * e1 
                 
        dw1 = alpha * delta1 * x.T           
        W1 = W1 + dw1
        
        dw2 = alpha * delta * y1.T           
        W2 = W2 + dw2
    return W1, W2

def TestMulticlass():
    X = np.zeros((5, 5, 9))
    
    # Original digit 1
    X[:, :, 0] = [[0, 1, 1, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 1, 1, 1, 0]]
    
    # Digit 2
    X[:, :, 1] = [[1, 1, 1, 1, 0],
                  [0, 0, 0, 0, 1],
                  [0, 1, 1, 1, 0],
                  [1, 0, 0, 0, 0],
                  [1, 1, 1, 1, 1]]
    
    # Digit 3
    X[:, :, 2] = [[1, 1, 1, 1, 0],
                  [0, 0, 0, 0, 1],
                  [0, 1, 1, 1, 0],
                  [0, 0, 0, 0, 1],
                  [1, 1, 1, 1, 0]]
    
    # Digit 4
    X[:, :, 3] = [[0, 0, 0, 1, 0],
                  [0, 0, 1, 1, 0],
                  [0, 1, 0, 1, 0],
                  [1, 1, 1, 1, 1],
                  [0, 0, 0, 1, 0]]
    
    # Digit 5
    X[:, :, 4] = [[1, 1, 1, 1, 1],
                  [1, 0, 0, 0, 0],
                  [1, 1, 1, 1, 0],
                  [0, 0, 0, 0, 1],
                  [1, 1, 1, 1, 0]]
    
    # Variation 1: Digit 1 shifted right
    X[:, :, 5] = [[0, 0, 1, 1, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, 1, 1, 1]]
    
    # Variation 2: Digit 1 with thicker stroke
    X[:, :, 6] = [[0, 1, 1, 1, 0],
                  [0, 0, 1, 1, 0],
                  [0, 0, 1, 1, 0],
                  [0, 0, 1, 1, 0],
                  [0, 1, 1, 1, 1]]
    
    # Variation 3: Digit 1 just line
    X[:, :, 7] = [[0, 0, 1, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 1, 0, 0]]
    
    # Variation 1: Digit 4 another style
    X[:, :, 8] = [[0, 1, 0, 1, 0],
                  [0, 1, 0, 1, 0],
                  [0, 1, 1, 1, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, 0, 1, 0]]
    
    
    D = np.array([[1, 0, 0, 0, 0],
                  [0, 1, 0, 0, 0],
                  [0, 0, 1, 0, 0],
                  [0, 0, 0, 1, 0],
                  [0, 0, 0, 0, 1],
                  [1, 0, 0, 0, 0],
                  [1, 0, 0, 0, 0],
                  [1, 0, 0, 0, 0],
                  [0, 0, 0, 1, 0]])
    
    W1 = 2 * np.random.rand(50, 25) - 1
    W2 = 2 * np.random.rand(5, 50) - 1
    
    for _ in range(100):
        W1, W2 = MultiClass(W1, W2, X, D)
    
    return W1, W2

class DigitDrawingApp:
    def __init__(self, root, W1, W2):
        self.root = root
        self.W1 = W1
        self.W2 = W2
        self.root.title("Draw digit")
        
        self.grid = np.zeros((5, 5))
        
        self.cell_size = 50
        self.canvas = tk.Canvas(root, width=5 * self.cell_size, height=5 * self.cell_size, bg='white')
        self.canvas.pack(pady=10)
        
        self.cells = {}
        for i in range(5):
            for j in range(5):
                x1 = j * self.cell_size
                y1 = i * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size
                cell = self.canvas.create_rectangle(x1, y1, x2, y2, fill='white', outline='gray')
                self.cells[(i, j)] = cell
                self.canvas.tag_bind(cell, '<Button-1>', lambda event, row=i, col=j: self.toggle_cell(row, col))
        
        self.predict_button = tk.Button(root, text="Predict", command=self.predict)
        self.predict_button.pack(pady=5)
        
        self.clear_button = tk.Button(root, text="Clear", command=self.clear_grid)
        self.clear_button.pack(pady=5)
        
        self.result_label = tk.Label(root, text="Draw a digit")
        self.result_label.pack(pady=10)
    
    def toggle_cell(self, row, col):
        self.grid[row, col] = 1 if self.grid[row, col] == 0 else 0
        color = 'black' if self.grid[row, col] == 1 else 'white'
        self.canvas.itemconfig(self.cells[(row, col)], fill=color)
    
    def clear_grid(self):
        self.grid = np.zeros((5, 5))
        for i in range(5):
            for j in range(5):
                self.canvas.itemconfig(self.cells[(i, j)], fill='white')
        self.result_label.config(text="Draw a digit and click Predict")
    
    def predict(self):
        x = np.reshape(self.grid, (25, 1))
        v1 = np.matmul(self.W1, x)
        y1 = Sigmoid(v1)
        v = np.matmul(self.W2, y1)
        y = Softmax(v)
        
        predicted_digit = np.argmax(y) + 1
        probs = ", ".join([f"{i+1}: {float(np.round(y[i],2))}" for i in range(5)])
        result_text = f"Predicted Digit: {predicted_digit}\n{probs}"
        self.result_label.config(text=result_text)

def RealMultiClassGUI():
    W1, W2 = TestMulticlass()
    root = tk.Tk()
    app = DigitDrawingApp(root, W1, W2)
    root.mainloop()

if __name__ == '__main__':
    RealMultiClassGUI()