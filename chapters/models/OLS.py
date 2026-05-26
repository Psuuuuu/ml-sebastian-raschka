import numpy as np 

class OLS:
    '''
    Analytical solutions of linear regression using `system of linear equations`
    '''

    def fit(self, X, y):
        Xb = np.hstack((np.ones((X.shape[0], 1)), X))
        w = np.zeros(X.shape[1])
        z = np.linalg.inv(np.dot(Xb.T, Xb))
        w = np.dot(z, np.dot(Xb.T, y))
        self.w_ = w
        print(f'Slope: {w[1]:.3f}')
        print(f'Intercept: {w[0]:.3f}')

    def predict(self, X):
        Xb = np.hstack((np.ones((X.shape[0], 1)), X))
        return np.dot(Xb, self.w_)