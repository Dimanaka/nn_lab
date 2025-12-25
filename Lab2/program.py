def neuralNetwork(input, weights): # Визначення моделі нейронної мережі
    return wSum(input, weights)

def wSum(a,b): # Функція для розрахунку виходу нейронної мережі
    result = 0
    for i in range(len(a)):
        result += a[i] * b[i]
    return result

weights = [-0.06 , -0.25, 1.025] # Ваги мережі

dayPeriod = [4, 2, 4, 2, 3, 1] # Дані з датасету
sated = [1, 0, 0, 1, 0, 1]
weather = [2, 1, 3, 2, 1, 3]
mood = [1, 3, 2, 2, 1, 3]

N = 4 # Обираємо 5 рядок у датасеті
input = [dayPeriod[N],sated[N],weather[N]]

pred = neuralNetwork(input, weights)
print(pred) # Виводимо результат, округливши до цілого числа