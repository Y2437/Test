import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
matplotlib.use('TkAgg')
def step(x):
    return np.array(x>0,dtype=int)
def sigmoid(x):
    return 1/(1+np.exp(-x))
def relu(x):
    return np.maximum(0,x)
def softmax(x):
    c=np.max(x)
    return np.exp(x-c)/np.exp(x-c).sum()
def arctan(x):
    return np.arctan(x)
def test_draw_fun(fun):
    x=np.arange(-10,10,0.01)
    y=fun(x)
    plt.xlabel('x')
    plt.ylabel('y',rotation=0)
    plt.plot(x,y)
    plt.show()

if __name__ == '__main__':
    test_draw_fun(arctan)