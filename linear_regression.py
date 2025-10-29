import torch
import numpy as np
import matplotlib.pyplot as plt
import math

def load_data(filename):
    data = np.loadtxt(filename, delimiter=',')
    X = data[:,0]
    y = data[:,1]
    return X, y

cal = []
def cost_function(X, Y, w, b, m):
    loss = 0.
    for i in range(m):
        f_wb_i = w * X[i] + b
        res = f_wb_i - Y[i]
        cal.append(res)
        loss += res ** 2
    cost = loss / (2 * m)
    return cost

def gradient_function(X, Y, w, b, m):
    dj_dw = 0.
    dj_db = 0.
    for i in range(m):
        dj_dw += cal[i] * X[i]
        dj_db += cal[i]
    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db

X, Y = load_data("D:/Dataset/linear_regression.txt")
'''
#数据可视化
plt.scatter(X, Y, marker='x', c='r') 

# 设置标题
plt.title("Profits vs. Population per city")
# 设置y轴标签
plt.ylabel('Profit in $10,000')
# 设置x轴标签
plt.xlabel('Population of City in 10,000s')
plt.show()
'''

num_iters = 500000
m = X.shape[0]
w, b = 0., 0.
learning_rate = 0.001
for i in range(num_iters):
    cost = cost_function(X, Y, w, b, m)
    dj_dw, dj_db = gradient_function(X, Y, w, b, m)
    w -= learning_rate * dj_dw
    b -= learning_rate * dj_db
    cal.clear()
    
    if i % math.ceil((num_iters / 1000)) == 0 or i == (num_iters - 1):
        print(f"Iteration: {i : 6} Cost: {cost}")
#print(w, b) # w = 1.165865229530825 b = -3.2020327680502496 cost = 4.785146023608598

'''
#结果可视化
plt.scatter(X, Y, marker='x', c='r') 
plt.title("Profits vs. Population per city")
plt.ylabel('Profit in $10,000')
plt.xlabel('Population of City in 10,000s')
w, b = 1.165865229530825, -3.2020327680502496
x = np.linspace(5, 23, 1800)
y = w * x + b
plt.plot(x, y)
plt.show()
'''