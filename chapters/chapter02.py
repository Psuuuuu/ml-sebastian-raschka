
import numpy as np
import pandas as pd 
# import matplotlib.pyplot as plt 
from matplotlib import pyplot as plt

df = pd.read_csv(r'data/iris.csv', header=None, encoding='utf-8')

y = df.iloc[0:100, 4].values
y = np.where(y== 'Iris-setosa',1,0)
X = df.iloc[0:100, [0,2]].values

plt.scatter(X[:50, 0], X[:50,1],color='red', marker='o',label='Setosa')
plt.scatter(X[50:100, 0], X[50:100,1],color='blue', marker='s',label='Versicolor')
plt.xlabel('Sepal Length [cm]')
plt.ylabel('Petal length [cm]')
plt.legend( loc='upper left')
plt.show()

from models.perceptron import Perceptron

ppn = Perceptron(eta=0.1, n_iter=10)
ppn.fit(X=X,y=y,useNormal=True)
plt.plot(range(1,len(ppn.errors_)+1), ppn.errors_,marker='o')
plt.xlabel('Epochs')
plt.ylabel('Number of updates')
plt.show()

from plotting.visualize import plot_decision_regions

plot_decision_regions(X,y,classifier=ppn)
plt.xlabel('Sepal Length [cm]')
plt.ylabel('Petal Length [cm]')
plt.legend(loc='upper left')
plt.show()

from models.adalineGD import AdalineGD

fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10,4))

ada1 = AdalineGD(0.1,15).fit(X,y)

ax[0].plot(range(1, len(ada1.losses_) +1), np.log10(ada1.losses_), marker='o')
ax[0].set_xlabel('Epochs')
ax[0].set_ylabel('log(MSE)')
ax[0].set_title('Adaline- lr 0.1')

ada2 = AdalineGD(0.0001,15).fit(X,y)

ax[1].plot(range(1, len(ada2.losses_) +1), np.log10(ada2.losses_), marker='o')
ax[1].set_xlabel('Epochs')
ax[1].set_ylabel('log(MSE)')
ax[1].set_title('Adaline- lr 0.0001')

plt.show()


# standardization 

X_std = np.copy(X)

X_std[:,0] = (X[:,0] - X[:, 0].mean()) / X[:,0].std()
X_std[:,1] = (X[:,1] - X[:, 1].mean()) / X[:,1].std()

ada_gd = AdalineGD(0.5,20).fit(X_std,y)
plot_decision_regions(X_std,y,classifier=ada_gd)
plt.title('Adaline - Gradient descent')
plt.xlabel('Sepal length [std]')
plt.ylabel('Petal length [std]')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()

plt.plot(range(1,len(ada_gd.losses_)+1), ada_gd.losses_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Mean squared error')
plt.tight_layout()
plt.show()

from models.adalineSGD import AdalineSGD

ada_sgd = AdalineSGD(eta=0.01, n_iter=15).fit(X_std, y)
plot_decision_regions(X_std, y , classifier=ada_sgd)
plt.title('Adaline - Stochastic Gradient descent')
plt.xlabel('Sepal length [std]')
plt.ylabel('Petal length [std]')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()

plt.plot(range(1, len(ada_sgd.losses_) + 1), ada_sgd.losses_, marker='o')
plt.xlabel('Epochs')
plt.ylabel('Average loss')
plt.tight_layout()
plt.show()