### chapter 5: Compressing Data via Dimensionality Reduction
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from plotting.visualize import PlotConfig, plot_decision_regions
PlotConfig.enable_svg()


# Extracting the principal components step by step.

df_wine = pd.read_csv(r'data/wine.csv', header=None, skiprows=1)


from sklearn.model_selection import train_test_split

X, y = df_wine.iloc[:,1:].values, df_wine.iloc[:,0].values 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y,random_state=0) # type: ignore

# step 1: 
# standardize the  features 
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train_std = sc.fit_transform(X_train)
X_test_std = sc.transform(X_test)

# step 2: -Construct the covariance matrix 

cov_mat = np.cov(X_train_std.T)
eigen_vals, eigen_vecs = np.linalg.eig(cov_mat)
print('\nEigenvalues\n', eigen_vals)

# Total and explained variance 
tot = sum(eigen_vals)
var_exp = [(i/tot) for i in sorted(eigen_vals, reverse=True)]
cum_var_exp = np.cumsum(var_exp)

plt.bar(range(1,14), var_exp, align='center', label='Individual explained variance')
plt.step(range(1,14), cum_var_exp, where='mid', label='Cumulative explained variance')
plt.ylabel('Explained variance ratio')
plt.xlabel('Principal component index')
plt.legend(loc='best')
plt.tight_layout()
plt.show()

eigen_pairs = [(np.abs(eigen_vals[i]), eigen_vecs[:, i]) for i in range(len(eigen_vals))]
eigen_pairs.sort(key=lambda k: k[0], reverse=True)

w = np.hstack((eigen_pairs[0][1][:, np.newaxis],
               eigen_pairs[1][1][:, np.newaxis]))
print('Matrix W:\n', w)

X_train_std[0].dot(w)
X_train_pca = X_train_std.dot(w)

colors = ['r','b', 'g']
markers = ['o', 's', '^']
for l, c, m in zip(np.unique(y_train), colors, markers):
    print(l)
    plt.scatter(X_train_pca[y_train==l, 0],
                X_train_pca[y_train==l, 1],
                c=c, label=f'Class{l}', marker=m)
plt.xlabel('PC 1')
plt.ylabel('PC 2')
plt.legend(loc='lower left')
plt.tight_layout()
plt.show()


# Principal component analysis in scikit-learn 
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA 
from sklearn.multiclass import OneVsRestClassifier

pca = PCA(n_components=2)
lr = OneVsRestClassifier(LogisticRegression(random_state=1, solver='lbfgs'))
# lr = LogisticRegression(random_state=1, solver='lbfgs', multi_class='ovr')

X_train_pca = pca.fit_transform(X_train_std) 
X_test_pca = pca.transform(X_test_std)

lr.fit(X_train_pca, y_train)
plot_decision_regions(X_train_pca, y_train, classifier=lr, xlabel='PC 1', ylabel='PC 2')
plot_decision_regions(X_test_pca, y_test, classifier=lr, xlabel='PC 1', ylabel='PC 2')

pca = PCA(n_components=None)
X_train_pca = pca.fit_transform(X_train_std)
print(pca.explained_variance_ratio_)

# Assessing feature contributions \
df_wine = pd.read_csv(r'data/wine.csv')
loadings = eigen_vecs * np.sqrt(eigen_vals)
fig, ax = plt.subplots()
ax.bar(range(13), loadings[:, 0], align='center')
ax.set_ylabel('Loading for PC 1')
ax.set_xticks(range(13))
ax.set_xticklabels(df_wine.columns[1:], rotation=90)
# ax.set_yticks(np.arange(-1, 1.1, 0.5))
plt.ylim([-1,1])
plt.grid(axis='y')
plt.tight_layout()
plt.show()

sklearn_loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
fig, ax = plt.subplots()
ax.bar(range(13), sklearn_loadings[:, 0], align='center')
ax.set_ylabel('Loading for PC 1')
ax.set_xticks(range(13))
ax.set_xticklabels(df_wine.columns[1:], rotation=90)
# ax.set_yticks(np.arange(-1, 1.1, 0.5))
plt.ylim([-1,1])
plt.grid(axis='y')
plt.tight_layout()
plt.show()


##-------------- Supervised data compression via linear discriminant analysis-----------
np.set_printoptions(precision=4)
mean_vecs = []
for lable in range(1,4):
    mean_vecs.append(np.mean(X_train_std[y_train==lable], axis=0))
    print(f'MV {lable}: {mean_vecs[lable - 1]}\n')

# within-class scatter matrix, S_w

d = 13 # number of features 
S_w = np.zeros((d,d))
for label, mv in zip(range(1,4), mean_vecs):
    class_scatter = np.zeros((d,d))
    for row in X_train_std[y_train==label]:
        row, mv = row.reshape(d,1), mv.reshape(d,1)
        class_scatter += (row - mv).dot((row - mv).T)
        S_w += class_scatter 
print('Within-class scatter matrix:', f'{S_w.shape[0]}x{S_w.shape[1]}')

# assumption: class labels in the training dataset are uniformly distributed.
print('Class label distribution:', np.bincount(y_train)[1:], np.unique(y_train, return_counts=True))

# -- scaled within-class scatter matrix/ covariance matrix
d = 13
S_W = np.zeros((d,d))
for label, mv in zip(range(1,4), mean_vecs):
    class_scatter = np.cov(X_train_std[y_train==label].T)
    S_W += class_scatter 
print('Scaled within-class scatter matrix:', f'{S_W.shape[0]}x{S_W.shape[1]}')

# compute between-class scatter matrix S_B

mean_overall = np.mean(X_train_std , axis=0)
mean_overall = mean_overall.reshape(d,1)

d = 13 
S_B = np.zeros((d,d))
for i , mean_vec in enumerate(mean_vecs):
    n = X_train_std[y_train == i + 1, :].shape[0]
    mean_vec = mean_vec.reshape(d, 1) # make column vector 
    S_B += n * (mean_vec - mean_overall).dot((mean_vec - mean_overall).T)
print('Between - class scatter matrix:', f'{S_B.shape[0]}x{S_B.shape[1]}')

# seleecting linear discriminants for the new feature subspace 

eigen_vals, eigen_vecs = np.linalg.eig(np.linalg.inv(S_W).dot(S_B))
# sort eigenvalues in descending order
eigen_pairs = [(np.abs(eigen_vals[i]), eigen_vecs[:, i]) for i in range(len(eigen_vals))]
eigen_pairs = sorted(eigen_pairs, key=lambda K: K[0], reverse=True)
for eigen_val in eigen_pairs:
    print(eigen_val[0])

tot = sum(eigen_vals.real) # type: ignore
discr = [(i / tot) for i in sorted(eigen_vals.real, reverse=True)] # type: ignore
cum_discr = np.cumsum(discr)
plt.bar(range(1,14), discr, align='center', label = 'Individual discriminability')
plt.step(range(1,14), cum_discr, where='mid', label='Cumulative discriminability')
plt.ylabel('"Discriminability" ratio')
plt.xlabel('Linear Discriminants')
plt.ylim([-0.1, 1.1])
plt.legend(loc='best')
plt.tight_layout()
plt.show()

# stack the tow most discriminative eigenvector columns to create the transformation matrix 

W = np.hstack((eigen_pairs[0][1][:, np.newaxis].real, # type: ignore
                    eigen_pairs[1][1][:, np.newaxis].real)) # type: ignore
print('Matrix W:\n', W)

# projecting examples onto the new feature space 
X_train_lda = X_train_std.dot(W)
colors = ['r', 'b', 'g']
markers = ['o', 's', '^']
for l, c, m in zip(np.unique(y_train), colors, markers):
    plt.scatter(X_train_lda[y_train==l, 0],
                X_train_lda[y_train==l, 1]* (-1),
                # X_train_lda[y_train==l, 1],
                c=c, label=f'Class {l}', marker=m)
plt.xlabel('LD 1')
plt.ylabel('LD 2')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

## LDA via scikit-learn 

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
lda = LDA(n_components=2)
X_train_lda = lda.fit_transform(X_train_std, y_train)
lr = OneVsRestClassifier(LogisticRegression(random_state=1, solver='lbfgs'))
lr = lr.fit(X_train_lda, y_train)
plot_decision_regions(X_train_lda, y_train, classifier=lr, xlabel='LD 1', ylabel='LD 2')

X_test_lda = lda.transform(X_test_std)
plot_decision_regions(X_test_lda, y_test, classifier=lr, xlabel='LD 1', ylabel='LD 2')



## ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Nonlinear dimensionality reduction and visualization 

## t-SNE
from sklearn.datasets import load_digits
digits = load_digits()

fig, ax = plt.subplots(1,4)
for i in range(4):
    ax[i].imshow(digits.images[i], cmap='Greys') # pyright: ignore[reportAttributeAccessIssue]
plt.show()

y_digits = digits.target # type: ignore
X_digits = digits.data  # type: ignore

from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, init='pca', random_state=123)
X_digits_tsne = tsne.fit_transform(X_digits)

from plotting.visualize import plot_projection

plot_projection(X_digits_tsne, y_digits)
plt.axis("square")
plt.show()