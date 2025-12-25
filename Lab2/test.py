def neuralNetwork(input, weights): # Визначення моделі нейронної мережі
    n1 = wSum(input, weights) 
    n2 = wSum(input, weights1)
    out_weights = [n1, n2]
    result = wSum(out_weights, weights2)
    return result

def wSum(a,b): # Функція для розрахунку виходу нейронної мережі
    result = 0
    for i in range(len(a)):
        result += a[i] * b[i]
    return result

weights = [0.123, -0.456, 0.789]
weights1 = [-0.234, 0.567, 0.890]
weights2 = [0.345, 0.678]

dayPeriod = [4, 2, 4, 2, 3, 1] # Дані з датасету
sated = [1, 0, 0, 1, 0, 1]
weather = [2, 1, 3, 2, 1, 3]
mood = [1, 3, 2, 2, 1, 3]

for n in range(6):
    input = [dayPeriod[n],sated[n],weather[n]]
    pred = neuralNetwork(input, weights)
    print("For ", n,'row predictoin: ', round(pred,2)) 
    
input = [3,1, 3]
pred = neuralNetwork(input, weights)
print("Pred ",pred)