import numpy as np
# import pandas as pd
# from sklearn.datasets import load_breast_cancer
# from sklearn.model_selection import train_test_split


batch_size = 1
epochs = 10



# x, y = load_breast_cancer(return_X_y=True)

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1)



class Dense():
    def __init__(self,input_dim:int,output_dim:int):
        self.input = input_dim
        self.weights = np.random.ranf((input_dim,output_dim))
        self.biases = np.random.ranf((output_dim,))
    def __call__(self, x):
        return self._forward(x)
    def _forward(self,x):
        return x @ self.weights + self.biases



class activation:
    def Sigmoid(self,x):
            return 1 / (1 + np.exp(-x))

    def ReLU(self,x):
            return np.maximum(0,x)

    def Tanh(self,x):
            return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

    def softmax(self,x):
            return np.exp(x) / np.sum(np.exp(x),axis=1)

class model:
    def __init__(self):
        self.layer_1 = Dense(input_dim=32,output_dim=5)
        self.layer_2 = Dense(input_dim=5,output_dim=1)
        self.act = activation()
    def __call__(self,x):
        x = self.layer_1(x)
        x = self.act.ReLU(x)
        x = self.layer_2(x)
        x = self.act.ReLU(x)
        return x


mymodel = model()


for i in range(epochs):
    print(f"epoch {i+1}/{epochs}:")
    inputs = np.random.ranf((1,32))
    y = mymodel(inputs)
    print(y)
    
print("input:",inputs)
print("output: ",y)

