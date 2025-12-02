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
        if (X.shape[0] != Y.shape[0]):
            print(f"{X.shape[0]} and {X.shape[0]} didn't match !")
            exit(1)
        X = np.hstack([np.ones((len(Y), 1)), X])
        self._w_full = np.linalg.inv(X.T @ X) @ (X.T @ Y)
        
    def score(self,x_new,y_new):
        y_prediction = self.predict(x_new)
        return (1 - (sum(pow(y_new - y_prediction,2)) / sum(pow(y_new - np.mean(y_new),2))))[0]
