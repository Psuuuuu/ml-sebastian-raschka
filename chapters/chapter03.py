
import matplotlib.pyplot as plt
from sklearn import datasets
from typing import Any
import numpy as np 

iris: Any = datasets.load_iris()
X = iris.data[:,[2,3]]
y = iris.target
print('Class labels', np.unique(y))

from sklearn.model_selection import train_test_split


X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3, random_state=1, stratify=y)

print('Labels counts in y:', np.bincount(y))
print('Labels counts in y_train:', np.bincount(y_train))
print('Labels counts in y_test:', np.bincount(y_test))


# Features scaling -> standardize

from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(X_train)
X_train_std = sc.transform(X_train)
X_test_std = sc.transform(X_test)

# train a perceptron 
from sklearn.linear_model import Perceptron
ppn = Perceptron(eta0=0.1,random_state=1).fit(X_train_std, y_train)
y_pred = ppn.predict(X_test_std)
print('Misclassified examples: %d' %(y_test != y_pred).sum())

# performance metrics
from sklearn.metrics import accuracy_score
print(f'Accuracy: {accuracy_score(y_test,y_pred):.3f}')

print(f'Training Accuracy: {ppn.score(X_train_std,y_train)}')
print(f'Test Accuracy: {ppn.score(X_test_std,y_test)}')

# %config InlineBackend.figure_format = 'svg'
from plotting.visualize import plot_decision_regions

x_combined_std = np.vstack((X_train_std, X_test_std))
y_combined = np.hstack((y_train,y_test))
plot_decision_regions(X=x_combined_std, y=y_combined, classifier=ppn, test_idx=range(105,150))


### Sigmoid funciton 

def sigmoid(z):
    return 1.0/(1.0 + np.exp(-z))

z = np.arange(-7,7,0.1)

sigma_z = sigmoid(z)

plt.plot(z,sigma_z)
plt.axvline(0.0, color='k')
plt.ylim(-0.1, 1.1)
plt.xlabel('z')
plt.ylabel(r'$\sigma (z)$')
# y axis ticks and gridline
plt.yticks([0.0, 0.5, 1.0])
ax = plt.gca()
ax.yaxis.grid(True)
plt.title('Sigmoid function')
plt.tight_layout()
plt.show()

# loss
def loss_1(z):
    return - np.log(sigmoid(z))
def loss_0(z):
    return - np.log(1- sigmoid(z))

z = np.arange(-10,10,0.1)
sigma_z = sigmoid(z)
c1 = [loss_1(x) for x in z]
plt.plot(sigma_z, c1, label='L(w,b) if y=1')
c0 = [loss_0(x) for x in z]
plt.plot(sigma_z, c0, linestyle='--', label='L(w,b) if y=0')
plt.ylim(0.0, 5.1)
plt.xlim([0,1])
plt.xlabel(r'$\sigma(z)$')
plt.ylabel('L(w, b)')
plt.legend(loc='best')
plt.tight_layout()
plt.show()



## Logistic regression model 
X_train_01_subset = X_train_std[(y_train==0) | (y_train == 1)]
y_train_01_subset = y_train[(y_train == 0) | (y_train==1)]

from models.logisticRegressionGD import LogisticRegressionGD
lrgd = LogisticRegressionGD(eta=0.3, n_iter=1000, random_state=1).fit(X=X_train_01_subset,y=y_train_01_subset)

plot_decision_regions(X=X_train_01_subset,
                      y=y_train_01_subset,
                      classifier=lrgd,
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')


# Logistic regression using Scikit-learn
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

lr = OneVsRestClassifier(LogisticRegression(C=100.0, solver='lbfgs'))
lr.fit(X_train_std, y_train)

plot_decision_regions(x_combined_std,y_combined,classifier=lr, test_idx=range(106,150),
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')

# lr2 = LogisticRegression(C=100.0, solver='lbfgs', multi_class='multinomial')
# lr2.fit(X_train_std, y_train)

# plot_decision_regions(x_combined_std,y_combined,classifier=lr2, test_idx=range(106,150),
#                       xlabel='Petal length [standardized]',
#                       ylabel='Petal width [standardized]')


# predit proba for first 3 examples
lr.predict_proba(X_test_std[:3, :])
lr.predict_proba(X_test_std[:3, :]).sum(axis=1)
lr.predict_proba(X_test_std[:3, :]).argmax(axis=1)
lr.predict(X_test_std[:3, :])
#single example predicition. change input data shape
lr.predict(X_test_std[0, :].reshape(1,-1))


## L2 regularization path ofr the tow weight coefficients:
weights, params = [] , []
for c in np.arange(-5,5):
    # lr = OneVsRestClassifier(LogisticRegression(C=10.**c))
    lr = LogisticRegression(C=10.**c, multi_class='ovr')
    lr.fit(X_train_std, y_train)
    weights.append(lr.coef_[1])
    params.append(10.**c)
weights = np.array(weights)
plt.plot(params,weights[:,0], label='petal length')
plt.plot(params, weights[:,1], linestyle='--', label='Petal width')
plt.ylabel('weight coefficient')
plt.xlabel('C')
plt.legend(loc='upper left')
plt.xscale('log')
plt.show()

# weights, params = [] , []
# for c in np.arange(-5,5):
#     lr = OneVsRestClassifier(LogisticRegression(C=10.**c))
#     lr.fit(X_train_std, y_train)
#     weights.append(lr.estimators_[1].coef_[0])
#     params.append(10.**c)
# weights = np.array(weights)
# plt.plot(params,weights[:,0], label='petal length')
# plt.plot(params, weights[:,1], linestyle='--', label='Petal width')
# plt.ylabel('weight coefficient')
# plt.xlabel('C')
# plt.legend(loc='upper left')
# plt.xscale('log')
# plt.show()


##----------------- Maximum margin classification with support vector machines--------------------
from sklearn.svm import SVC

svm = SVC(kernel='linear', C=1.0, random_state=1)
svm.fit(X_train_std, y_train)
plot_decision_regions(x_combined_std, 
                      y_combined,
                      classifier=svm,
                      test_idx=range(105),
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')

from sklearn.linear_model import SGDClassifier # stochastic gradinet
ppn = SGDClassifier(loss='perceptron')
lr = SGDClassifier(loss='log')
svm = SGDClassifier(loss='hinge')

##-----------------------Kernel methods for linearly inseparable data 
import matplotlib.pyplot as plt 
import numpy as np 

np.random.seed(1)
X_xor = np.random.randn(200,2)
y_xor = np.logical_xor(X_xor[:,0] > 0,
                       X_xor[:,1] > 0)
y_xor = np.where(y_xor, 1,0)
plt.scatter(X_xor[y_xor == 1, 0],
            X_xor[y_xor == 1, 1],
            c='royalblue',
            marker='s',
            label='class 1')

plt.scatter(X_xor[y_xor == 0, 0],
            X_xor[y_xor == 0, 1],
            c='tomato',
            marker='o',
            label='class 0')
plt.xlim([-3,3])
plt.ylim([-3,3])
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend(loc='best')
plt.tight_layout()
plt.show()

svm = SVC(kernel='linear', C=1.0, random_state=1)
svm.fit(X_xor, y=y_xor)
plot_decision_regions(X_xor, 
                      y_xor,
                      classifier=svm,
                      test_idx=None,
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')
from plotting.visualize import plot_decision_regions_plotnine
plot_decision_regions_plotnine(X_xor, 
                      y_xor,
                      classifier=svm,
                      test_idx=None,
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')

##------- Kernel trick
svm = SVC(kernel='rbf',gamma=0.10, C=1.0, random_state=1)
svm.fit(X_xor, y=y_xor)
plot_decision_regions(X_xor, 
                      y_xor,
                      classifier=svm,
                      test_idx=None,
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')
from plotting.visualize import plot_decision_regions_plotnine
plot_decision_regions_plotnine(X_xor, 
                      y_xor,
                      classifier=svm,
                      test_idx=None,
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')

##------- Kernel trick on iris flower dataset
svm = SVC(kernel='rbf',gamma=100, C=1.0, random_state=1)
svm.fit(X_train_std, y=y_train)
plot_decision_regions(x_combined_std, 
                      y_combined,
                      classifier=svm,
                      test_idx=range(105,150),
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')
from plotting.visualize import plot_decision_regions_plotnine
plot_decision_regions_plotnine(x_combined_std, 
                      y_combined,
                      classifier=svm,
                      test_idx=range(105,150),
                      xlabel='Petal length [standardized]',
                      ylabel='Petal width [standardized]')


## --------------------------- Decision tree learning-------------------------

def entropy(p):
    return - p * np.log2(p) - (1-p) * np.log2((1-p))
x = np.arange(0.0, 1.0,0.01)
ent = [entropy(p) if p != 0 else None for p in x]
plt.ylabel('Entropy')
plt.xlabel('Class-membership probability p(i=1)')
plt.plot(x, np.array(ent))
plt.show()

def gini(p):
    return p*(1-p) + (1 - p) * (1- (1-p))
# def entropy(p):
#     return - p*np.log2(p) - (1-p)*np.log2((1-p))
def error(p):
    return 1-np.max([p,1-p])
x = np.arange(0.0, 1.0, 0.01)
ent = [entropy(p) if p != 0 else None for p in x]
sc_ent = [e*0.5 if e else None for e in ent]
err = [error(i) for i in x]
fig = plt.figure()
ax = plt.subplot(111)
for i, lab, ls, c, in zip([ent, sc_ent, gini(x), err],
                          ['Entropy', 'Entropy (scaled)', 'Gini impurity', 'Miscalssification error'],
                          ['-','-','--','-.'],
                          ['black', 'lightgray', 'red', 'green', 'cyan']):
    line = ax.plot(x, i, label=lab, linestyle=ls, lw=2, color=c)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=5, fancybox=True, shadow=False)
ax.axhline(y=0.5, linewidth=1, color='k', linestyle='--')
ax.axhline(y=1.0, linewidth=1, color='k', linestyle='--')
plt.ylim([0,1.1])
plt.xlabel('p(i=1)')
plt.ylabel('impurity index')
plt.show()





from sklearn.tree import DecisionTreeClassifier
tree_model = DecisionTreeClassifier(criterion='gini',
                                    max_depth=4,
                                    random_state=1)
tree_model.fit(X_train, y_train)
X_combined = np.vstack((X_train, X_test))
y_combined = np.hstack((y_train, y_test))
plot_decision_regions(X_combined,
                      y_combined,
                      classifier=tree_model,
                      test_idx=range(105,150),
                      xlabel='Petal length [cm]',
                      ylabel='Petal width [cm]')
# plot_decision_regions_plotnine(X_combined,
#                       y_combined,
#                       classifier=tree_model,
#                       test_idx=range(105,150),
#                       xlabel='Petal length [cm]',
#                       ylabel='Petal width [cm]')
from sklearn import tree
features_names = ['Sepal length', 'Sepal width', 'Petal length', ' Petal width']
tree.plot_tree(tree_model,
               feature_names=features_names,
               filled=True)
plt.show()


###------------ random foreset
from sklearn.ensemble import RandomForestClassifier
forest = RandomForestClassifier(n_estimators=25,
                                random_state=1,
                                n_jobs=6)
forest.fit(X_train, y_train)
plot_decision_regions(X_combined, y_combined,
                      classifier=forest, test_idx=range(105,150),
                      xlabel='Petal length [cm]',
                      ylabel='Petal with [cm]')

##-------------------- k-nearest neighbours - a lazy learning algorithm
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5, p=2, metric='minkowski')
knn.fit(X_train_std, y_train)
plot_decision_regions(x_combined_std, y_combined,
                      classifier=knn, test_idx=range(105,150),
                      xlabel='Petal length [cm]',
                      ylabel='Petal with [cm]')