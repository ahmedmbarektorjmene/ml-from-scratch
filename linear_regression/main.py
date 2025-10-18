import numpy as np


class LinearRegression:
    def __init__(self):
        self._w_full = None

    def predict(self, x_new):
        if (self._w_full is None):
            print("you cannot predict until you fit !")
            exit(0)
        return x_new * self._w_full[1][0] + self._w_full[0][0]

    def fit(self, X, Y):
        if (X.shape != Y.shape):
            print("X.shape and Y.shape didn't match !")
            exit(1)
        X = np.hstack([np.ones((len(Y), 1)), X]) 
        self._w_full = np.linalg.inv(X.T @ X) @ (X.T @ Y)
    def score(self,x_new,y_new):
        y_prediction = self.predict(x_new)
        return (1 - (sum(pow(y_new - y_prediction,2)) / sum(pow(y_new - np.mean(y_new),2))))[0]



model = LinearRegression()


X = np.array([[i] for i in range(30,50)])
Y = X / 2 + 2 # linear function


X_new = np.array([[6], [7], [8], [9], [10], [11], [12], [100]])
Y_new = X_new / 2 + 2


model.fit(X, Y)

import seaborn as sns

sns.catplot(X_new)

print(model.score(X_new,Y_new))