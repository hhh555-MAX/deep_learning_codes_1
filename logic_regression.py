import torch
import matplotlib.pyplot as plt
import numpy as np
import math

def load_data(filename):
    data = np.loadtxt(filename, delimiter=',')
    X = data[:,:2]
    y = data[:,2]
    return X, y

def plot_data(X, y, pos_label="y=1", neg_label="y=0"):
    positive = y == 1
    negative = y == 0
    
    # Plot examples
    plt.plot(X[positive, 0], X[positive, 1], 'k+', label=pos_label)
    plt.plot(X[negative, 0], X[negative, 1], 'yo', label=neg_label)
       
def sigmod(z):
    return 1./ (1 + np.exp(-z))

def cost_function(X, Y, W, b, m, n):#加入正则化需再补充一个参数lambda
    loss = 0
    for i in range(m):
        z_wb_i = np.dot(X[i], W) + b
        f_wb_i = sigmod(z_wb_i)
        loss += -Y[i] * np.log(f_wb_i) - ((1 - Y[i]) * np.log(1 - f_wb_i))
    cost = loss / m
    '''
    #加入正则化
    punish = 0.
    for i in range(n):
        punish += W[i] ** 2
    punish  *= lambda / (2 * m)
    cost += punish
    '''
    return cost

def gradient_function(X, Y, W, b, m, n):#加入正则化需再补充一个参数lambda
    dj_dw = []
    f_wb = []
    dj_db_temp = 0.
    for i in range(m):
        z_wb_i = np.dot(X[i], W) + b
        f_wb_i = sigmod(z_wb_i)
        f_wb.append(f_wb_i)
        dj_db_temp += f_wb_i - Y[i]
    dj_db = dj_db_temp / m

    for j in range(n):
        dj_dwj_temp = 0.
        for i in range(m):
            dj_dwj_temp += (f_wb[i] - Y[i]) * X[i][j]
        dj_dwj = dj_dwj_temp / m
        '''
        #加入正则化
        dj_dwj += lambda * W[j] / m
        '''
        dj_dw.append(dj_dwj)
    
    return dj_dw, dj_db

X_train, y_train = load_data("D:/Dataset/logic_regression.txt")
'''
#数据可视化
plot_data(X_train, y_train[:], pos_label="Admitted", neg_label="Not admitted")
plt.ylabel('Exam 2 score') 
plt.xlabel('Exam 1 score') 
plt.legend(loc="best")
W_res = [0.19215361, 0.1855299]
b_res = -22.85366256370435
x = np.linspace(30, 100, 70)
y =  - (W_res[0] / W_res[1] ) * x - b_res / W_res[1]
plt.plot(x, y)
plt.show()
'''
m, n = X_train.shape
W = np.zeros(n)
b = 0.
learning_rate = 0.001
num_iters = 5000000
for i in range(num_iters):
    cost = cost_function(X_train, y_train, W, b, m, n)
    dj_dw, dj_db = gradient_function(X_train, y_train, W, b, m, n)
    for j in range(n):
        W[j] -= learning_rate * dj_dw[j]
    b = b - learning_rate * dj_db

    if i % math.ceil((num_iters / 10000)) == 0 or i == (num_iters - 1):
        print(f"Iteration: {i : 4} Cost: {cost}")

print(W) # w = [0.19215361 0.1855299]
print(b) # b = -22.85366256370435
