## Chapter 4: Building Good training datasets - data preprocessing

##-- Identifying missing values in tabular data

import enum
import pandas as pd 
from io import StringIO
csv_data = '''a,b,c,d
        1.0,2.0,3.0,4.0
        5.0,6.0,,8.0
        10.0,11.0,12.0,'''

df = pd.read_csv(StringIO(csv_data))

df.isnull()
df.isnull().sum()
df.values
df.dropna(axis=0)
df.dropna(axis=1)

df.dropna(how='all') # drop row if the entire row is na
df.dropna(thresh=4) # drop row that have fewer than 4 real values

df.dropna(subset=['c']) # drop where NaN appear in the specified column

#----------------------------------- Interpolation techniques---------------------

# SimpleImputer
from sklearn.impute import SimpleImputer
import numpy as np 

imr = SimpleImputer(missing_values=np.nan, strategy='mean')
imr = imr.fit(df.values)
imputed_data = imr.transform(df.values)
# imputed_data

# same but using pandas 
df.fillna(df.mean())

# KNNImputer 
from sklearn.impute import KNNImputer
imk = KNNImputer(missing_values=np.nan, n_neighbors=2)
imk.fit(df.values)
imk_imputeddata = imk.transform(df.values)


#----------------- Categorical data encoding with pandas 
df = pd.DataFrame([
    ['green', 'M', 10.1, 'class2'],
    ['red', 'L', 13.5, 'class1'],
    ['blue', 'XL', 15.3, 'class2']
    ])
df.columns =['color', 'size', 'price', 'classlabel']

# mapping ordinal features 
size_mapping = {'XL':3,
                'L':2,
                'M': 1}

df['size'] = df['size'].map(size_mapping)

# inverse mapping 
inv_size_mapping = {v: k for k, v in size_mapping.items()}

##- encoding class lables 

class_mapping = {label: idx for idx, label in enumerate(np.unique(df['classlabel']))}
df['classlabel'] = df['classlabel'].map(class_mapping)

inv_class_mapping = {v: k for k, v in class_mapping.items()}

# LabelEncoder from sklearn 
from sklearn.preprocessing import LabelEncoder
class_le = LabelEncoder()
y = class_le.fit_transform(df['classlabel'].values) # type: ignore ##.values

# inverse transfrom 
y_decode = class_le.inverse_transform(y) # type: ignore

##--------- one hot encoding 

from sklearn.preprocessing import OneHotEncoder
X = df[['color','size','price']].values
color_ohe = OneHotEncoder()
color_ohe.fit_transform(X[:,0].reshape(-1,1)).toarray() # type: ignore

# colulmn transformer 

from sklearn.compose import ColumnTransformer
X = df[['color','size','price']].values
c_transf = ColumnTransformer([('onehot', OneHotEncoder(), [0]),
                              ('nothing', 'passthrough', [1,2])])
c_transf.fit_transform(X).astype(float) # type: ignore

# one hot encoding using pandas 
pd.get_dummies(df[['price','color','size']])
pd.get_dummies(df[['price','color','size']], drop_first=True)

c_transf = ColumnTransformer([('onehot', OneHotEncoder(categories='auto', drop='first'), [0]),
                              ('nothing', 'passthrough', [1,2])])
c_transf.fit_transform(X).astype(float) # type: ignore

# Optiona: encoding ordinal features | Value-threshold approach

df['x > M'] = df['size'].apply(lambda x: 1 if x in {'L', "XL"} else 0)
df['x > L'] = df['size'].apply(lambda x: 1 if x == 'XL' else 0)


##---------- Partitioning a dataset into separate training and test datasets------------

# df_wine = pd.read_csv('https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data', header=None)

# df_wine.columns = ['Class label', 'Alcohol','Malic acid', 'Ash','Alcalinity of ash', 
#                    'Magnesium','Total phenols', 'Flavanoids','Nonflavanoid phenols',
#                    'Proanthocyanins','Color intensity', 'Hue','OD280/OD315 of diluted wines','Proline']

# df_wine.to_csv(r'.\data\wine.csv', index=None) # type: ignore
import pandas as pd
import numpy as np
df_wine = pd.read_csv('data/wine.csv')

print('Class labels', np.unique(df_wine['Class label']))

from sklearn.model_selection import train_test_split

X, y = df_wine.iloc[:, 1:].values, df_wine.iloc[:, 0].values 

X_train, X_test, y_train, y_test = train_test_split(X,y,
                                                    test_size=0.3,
                                                    random_state=0,
                                                    stratify=y)  # type: ignore


##---------------- Feature scaling---------------
# NORMALIZATION--> min-max scaling
from sklearn.preprocessing import MinMaxScaler
mms = MinMaxScaler()
X_train_norm = mms.fit_transform(X_train)
X_test_norm = mms.transform(X_test)

# standardization vs min-max normalization 
ex = np.array([0,1,2,3,4,5])
print('Standardized:', (ex - ex.mean()) / ex.std())
print('Normalized:', (ex-ex.min()) / (ex.max() - ex.min()))

# STANDARDIZATION
from sklearn.preprocessing import StandardScaler
stdsc = StandardScaler()
X_train_std = stdsc.fit_transform(X_train)
X_test_std = stdsc.transform(X_test)

## -------------------------L1 & L2 regularization as penalties against model complexity
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
lr = OneVsRestClassifier(estimator=LogisticRegression(penalty='l1', C=1.0, solver='liblinear'))
# lr = LogisticRegression(penalty='l1', C=1.0, solver='liblinear', multi_class='ovr')
lr.fit(X_train_std, y_train)
print('Training accuracy:', lr.score(X_train_std, y_train))
print('Test  accuracy:', lr.score(X_test_std, y_test))
# lr.intercept_
intercepts = np.array([clf.intercept_ for clf in lr.estimators_]) # type: ignore  Bias unit
coefs = np.array([clf.coef_ for clf in lr.estimators_]) # type: ignore   values of weights

import matplotlib.pyplot as plt 

fig = plt.figure()
ax = plt.subplot(111)
colors = ['blue','green','red','cyan','magenta','yellow','black','pink','lightgreen','lightblue','gray',
          'indigo','orange']
weights, params = [],[]
for c in np.arange(-4.0,6.0):
    lr = LogisticRegression(penalty='l1',C=10.**c,solver='liblinear',multi_class='ovr', random_state=0)
    lr.fit(X_train_std, y_train)
    weights.append(lr.coef_[1])
    params.append(10**c)

weights = np.array(weights)
for column, color in zip(range(weights.shape[1]), colors):
    plt.plot(params, weights[:,column],
             label=df_wine.columns[column+1],
             color = color)
plt.axhline(0,color='black', linestyle='--',linewidth=3)
plt.xlim([10**(-5), 10**5])
plt.ylabel('Weight coefficient')
plt.xlabel('C (inverse regularization strength)')
plt.xscale('log')
plt.legend(loc='upper left')
ax.legend(loc='upper center', 
          bbox_to_anchor=(1.38, 1.03), ncol=1, fancybox=True)
plt.show()


from plotting.visualize import PlotConfig
PlotConfig.enable_svg()
##----------------------- Sequential feature selection algorithms---------------
import matplotlib.pyplot as plt 
from sklearn.neighbors import KNeighborsClassifier
from models.SBS import SBS
knn = KNeighborsClassifier(n_neighbors=5)
sbs = SBS(knn, k_features=1)
sbs.fit(X_train_std , y_train)

k_feat = [len(k) for k in sbs.subsets_]
plt.plot(k_feat, sbs.scores_, marker='o')
plt.ylim([0.7, 1.02])
plt.ylabel('Accuracy')
plt.xlabel('Number of features')
plt.grid()
plt.tight_layout()
plt.show()

k3 = list(sbs.subsets_[10])
print(df_wine.columns[1:][k3])

knn.fit(X_train_std, y_train)
print('Training accuracy:', knn.score(X_train_std, y_train))
print('Test accuracy:', knn.score(X_test_std, y_test))

knn.fit(X_train_std[:,k3], y_train)
print('Training accuracy:', knn.score(X_train_std[:,k3], y_train))
print('Test accuracy:', knn.score(X_test_std[:,k3], y_test))

## -------------------Assessing feature importance with random forests----------------
from sklearn.ensemble import RandomForestClassifier
feat_labels = df_wine.columns[1:]

forest = RandomForestClassifier(n_estimators=500, random_state=1)
forest.fit(X_train, y_train)
importances = forest.feature_importances_
indices = np.argsort(importances)[::-1]
for f in range(X_train.shape[1]):
    print("%2d) %-*s %f" % (f +1, 30, feat_labels[indices[f]], importances[indices[f]]))

plt.title('Feature importance')
plt.bar(range(X_train.shape[1]),importances[indices], align='center')
plt.xticks(range(X_train.shape[1]), feat_labels[indices], rotation=90) # type: ignore
plt.xlim([-1, X_train.shape[1]])
plt.tight_layout()
plt.show()

from sklearn.feature_selection import SelectFromModel
sfm = SelectFromModel(forest, threshold=0.1, prefit=True)
X_selected = sfm.transform(X_train)
print('Number of features that meet this threshold', 'criterion:', X_selected.shape[1]) # type: ignore

for f in range(X_selected.shape[1]): # type: ignore
    print("%2d) %-*s %f" % (f + 1, 30, feat_labels[indices[f]],importances[indices[f]]))

for f in range(X_selected.shape[1]): # type: ignore
    print(f"{f+1:2d}) {feat_labels[indices[f]]:<30} {importances[indices[f]]:.6f}")
