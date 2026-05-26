## Chapter 9: Predicting Continuous Target Variables with Regression Analysis
import matplotlib.pyplot as plt
from plotting.visualize import PlotConfig, plot_decision_regions
PlotConfig.enable_svg()

## Loading the Ames Housing dataset into DataFrame

import pandas as pd 

columns = ['Overall Qual', 'Overall Cond', 'Gr Liv Area', 'Central Air', 'Total Bsmt SF', 'SalePrice']

df = pd.read_csv('http://jse.amstat.org/v19n3/decock/AmesHousing.txt', sep='\t',usecols=columns)
df.head()

# df.to_csv(r'data/ames.csv',index=False)

df.shape

df['Central Air'] = df['Central Air'].map({'N':0,'Y':1})

df.isnull().sum(axis=0)
df =df.dropna(axis=0)
df.isnull().sum(axis=0)


# Visualizing the important characteristics of a dataset

from mlxtend.plotting import scatterplotmatrix

scatterplotmatrix(df.to_numpy(), figsize=(12,10), names=df.columns, alpha=0.5)
plt.tight_layout()
plt.show()

# looking at relationships using a correlation matrix 
import numpy as np 
from mlxtend.plotting import heatmap

cm = np.corrcoef(df.to_numpy().T)
hm = heatmap(cm, row_names=df.columns, column_names=df.columns)
plt.tight_layout()
plt.show()

# implementing an ordinary least squares linear regression model 

# solving regression for regression parameters with gradient descent

X = df[['Gr Liv Area']].to_numpy()
y = df['SalePrice'].to_numpy()

from sklearn.preprocessing import StandardScaler
sc_x = StandardScaler()
sc_y = StandardScaler()

X_std = sc_x.fit_transform(X)
y_std = sc_y.fit_transform(y[:,np.newaxis]).flatten()

from models.linearRegressionGD import LinearRegressionGD

lr = LinearRegressionGD(eta=0.1)
lr.fit(X_std,y_std)

plt.plot(range(1,lr.n_iter+1), lr.losses_)
plt.ylabel('MSE')
plt.xlabel('Epoch')
plt.show()

def lin_regplot(X, y, model):
    plt.scatter(X, y, c='steelblue', edgecolors='white', s=70)
    plt.plot(X, model.predict(X), color='black', lw=2)

lin_regplot(X_std, y_std, lr)
plt.xlabel('Living area above ground (standardized)')
plt.ylabel('Scale price (standardized)')
plt.show()

feature_std = sc_x.transform(np.array([[2500]]))
target_std = lr.predict(feature_std)
target_reverted = sc_y.inverse_transform(target_std.reshape(-1,1))
print(f'Scales price: ${target_reverted.flatten()[0]:.2f}')

print(f'Slope: {lr.w_[0]:.3f}')
print(f'Intercept: {lr.b_[0]:.3f}')

##--- Estimating the coefficient of a regression model via scikit-learn 

from sklearn.linear_model import LinearRegression

slr = LinearRegression()

slr.fit(X, y)
y_pred = slr.predict(X)
print(f'Slope: {slr.coef_[0]:.3f}')
print(f'Intercept: {slr.intercept_:.3f}')

lin_regplot(X, y, slr)
plt.xlabel('Living area above ground in square feet')
plt.ylabel('Scale price in U.S. dollars')
plt.tight_layout()
plt.show()

# analytical solutions of lienar regression using system of lienar equations 

from models.OLS import OLS

ols = OLS()

ols.fit(X,y)

ols.predict(X[0].reshape(1,-1))

lin_regplot(X, y, ols)
plt.xlabel('Living area above ground in square feet')
plt.ylabel('Scale price in U.S. dollars')
plt.tight_layout()
plt.show()


##------- Fitting a robust regression model using RANSAC

from sklearn.linear_model import RANSACRegressor

ransac = RANSACRegressor(
    estimator=LinearRegression(),
    max_trials=100,
    min_samples=0.95,
    residual_threshold=None,
    random_state=123
)

ransac.fit(X,y)

inlier_mask = ransac.inlier_mask_
outlier_mask = np.logical_not(inlier_mask)
line_X = np.arange(3,10,1)
line_y_ransac = ransac.predict(line_X[:,np.newaxis])
plt.scatter(X[inlier_mask], y[inlier_mask],
            c='steelblue', edgecolor= 'white', marker='o', label='inliers')
plt.scatter(X[outlier_mask], y[outlier_mask],
            c='limegreen', edgecolor='white', marker='s', label='Outliers')
plt.plot(line_X, line_y_ransac, color='black', lw=2)
plt.xlabel('Living area above ground in squre feet')
plt.ylabel('Sale price in U.S. dollars')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()

print(f'Slope: {ransac.estimator_.coef_[0]:.3f}')
print(f'Intercept: {ransac.estimator_.intercept_:.3f}')

# mad 

def median_absolute_deviation(data):
    return np.median(np.abs(data - np.median(data)))

print(median_absolute_deviation(y))

#---------- Evaluating the performance of lienar regression models 

from sklearn.model_selection import train_test_split

target = 'SalePrice'

features = df.columns[df.columns!= target]

X = df[features].to_numpy()
y = df[target].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=123)

slr = LinearRegression()
slr.fit(X_train, y_train)
y_train_pred = slr.predict(X_train)
y_test_pred = slr.predict(X_test)

# Residual plots 
x_max = np.max([np.max(y_train_pred), np.max(y_test_pred)])
x_min = np.min([np.min(y_train_pred),np.min(y_test_pred)])

fig, (ax1, ax2) = plt.subplots(1,2, figsize=(7,3), sharey=True)

ax1.scatter(
    y_test_pred, y_test_pred - y_test,
    c='limegreen', marker='s',
    edgecolor='white',
    label='Test data'
)

ax2.scatter(
    y_train_pred, y_train_pred - y_train,
    c='steelblue', marker='o', edgecolor='white',
    label='training data'
)
ax1.set_ylabel('Residuals')

for ax in (ax1, ax2):
    ax.set_xlabel('Predicted values')
    ax.legend(loc='upper left')
    ax.hlines(y=0, xmin=x_min-100, xmax=x_max+100, color = 'black', lw=2)
plt.tight_layout()
plt.show()

## MSE

from sklearn.metrics import mean_squared_error
mse_train = mean_squared_error(y_train,y_train_pred)
mse_test = mean_squared_error(y_test,y_test_pred)
print(f'MSE train: {mse_train:.2f}')
print(f'MSE test: {mse_test:.2f}')

# MAE 
from sklearn.metrics import mean_absolute_error
mae_train = mean_absolute_error(y_train, y_train_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)
print(f'MAE train: {mae_train:.2f}')
print(f'MAE test: {mae_test:.2f}')

# coefficient of determination R^2

from sklearn.metrics import r2_score

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
print(f'R^2 train: {train_r2:.3f}, test: {test_r2:.3f}')

## ------- Using regularized methods for regression

# ridge regression
from sklearn.linear_model import Ridge
ridge = Ridge(alpha=1.0)
print(f'R^2 Ridge: {ridge.fit(X, y).score(X,y)}')
# Lasso 
from sklearn.linear_model import Lasso
lasso = Lasso(alpha=0.1)
print(f'R^2 lasso: {lasso.fit(X, y).score(X,y)}')
# elastic net 
from sklearn.linear_model import ElasticNet
elanet = ElasticNet(alpha=1.0, l1_ratio=0.5)

elanet.fit(X, y).score(X,y)
print(f'R^2 elanet: {elanet.fit(X, y).score(X,y)}')

# Turning a linear regression model into a curve-polynomial regression

# Adding polynomial terms using scikit-learn 

#1
from sklearn.preprocessing import PolynomialFeatures
X = np.array([258.0, 270.0, 294.0, 
              320.0, 342.0, 368.0, 
              396.0, 446.0, 480.0, 586.0])\
             [:, np.newaxis]

y = np.array([236.4, 234.4, 252.8, 
              298.6, 314.2, 342.2, 
              360.8, 368.0, 391.2,
              390.8])

lr = LinearRegression()
pr = LinearRegression()
quadratic = PolynomialFeatures(degree=2)
X_quad = quadratic.fit_transform(X)
#2
lr.fit(X,y)
X_fit = np.arange(250, 600, 10)[:, np.newaxis]
y_lin_fit = lr.predict(X_fit)
#3
pr.fit(X_quad,y)
y_quad_fit = pr.predict(quadratic.fit_transform(X_fit))
#4
plt.scatter(X,y,label='Training points')
plt.plot(X_fit, y_lin_fit, label='Linear fit', linestyle='--')
plt.plot(X_fit, y_quad_fit, label='Quadratic fit')
plt.xlabel('Explanatory variabel')
plt.ylabel('Predicted or known traget values')
plt.legend(loc='upper left')
plt.tight_layout()
plt.show()

y_lin_pred = lr.predict(X)
y_quad_pred = pr.predict(X_quad)
mse_lin = mean_squared_error(y,y_lin_pred)
mse_quad = mean_squared_error(y, y_quad_pred)
print(f'Training MSE linear: {mse_lin:.3f}',
      f', Quadratic: {mse_quad:.3f}')

r2_lin = r2_score(y, y_lin_pred)
r2_quad = r2_score(y, y_quad_pred)
print(f'Training R^2 Linear: {r2_lin:.3f}',
      f', Quadratic: {r2_quad:.3f}')

#---- Modelilng nonlinear relationships in the Ames Housing dataset 

X = df[['Gr Liv Area']].to_numpy()
y = df['SalePrice'].to_numpy()
X = X[(df['Gr Liv Area'] < 4000)]
y = y[(df['Gr Liv Area'] < 4000)]

regr = LinearRegression()

# create quadratic and cubic features 
quadratic = PolynomialFeatures(degree=2)
cubic = PolynomialFeatures(degree=3)
X_quad = quadratic.fit_transform(X)
X_cubic = cubic.fit_transform(X)

# fit to features 

X_fit = np.arange(X.min()-1, X.max()+2, 1)[:, np.newaxis]
regr = regr.fit(X,y)
y_lin_fit = regr.predict(X_fit)
linear_r2 = r2_score(y, regr.predict(X))
regr = regr.fit(X_quad, y)
y_quad_fit = regr.predict(quadratic.fit_transform(X_fit))
quadratic_r2 = r2_score(y, regr.predict(X_quad))
regr = regr.fit(X_cubic, y)
y_cubic_fit = regr.predict(cubic.fit_transform(X_fit))
cubic_r2 = r2_score(y, regr.predict(X_cubic))

# plot results 
plt.scatter(X, y , label='Training points', color='lightgray')
plt.plot(X_fit, y_lin_fit, label=f'Linear (d=1), $R^2$={linear_r2:.2f}',
         color = 'blue',
         lw=2,
         linestyle=':')
plt.plot(X_fit, y_quad_fit, label=f'Quadratic (d=1), $R^2$={quadratic_r2:.2f}',
         color = 'red',
         lw=2,
         linestyle='-')
plt.plot(X_fit, y_cubic_fit, label=f'Cubic (d=1), $R^2$={cubic_r2:.2f}',
         color = 'green',
         lw=2,
         linestyle='--')

plt.xlabel('Living area above groudn in square feet')
plt.ylabel('Sale price in U.S. dollars')
plt.legend(loc='upper left')
plt.show()


X = df[['Overall Qual']].to_numpy()
y = df['SalePrice'].to_numpy()
X = X[(df['Gr Liv Area'] < 4000)]
y = y[(df['Gr Liv Area'] < 4000)]

regr = LinearRegression()

# create quadratic and cubic features 
quadratic = PolynomialFeatures(degree=2)
cubic = PolynomialFeatures(degree=3)
X_quad = quadratic.fit_transform(X)
X_cubic = cubic.fit_transform(X)

# fit to features 

X_fit = np.arange(X.min()-1, X.max()+2, 1)[:, np.newaxis]
regr = regr.fit(X,y)
y_lin_fit = regr.predict(X_fit)
linear_r2 = r2_score(y, regr.predict(X))
regr = regr.fit(X_quad, y)
y_quad_fit = regr.predict(quadratic.fit_transform(X_fit))
quadratic_r2 = r2_score(y, regr.predict(X_quad))
regr = regr.fit(X_cubic, y)
y_cubic_fit = regr.predict(cubic.fit_transform(X_fit))
cubic_r2 = r2_score(y, regr.predict(X_cubic))

# plot results 
plt.scatter(X, y , label='Training points', color='lightgray')
plt.plot(X_fit, y_lin_fit, label=f'Linear (d=1), $R^2$={linear_r2:.2f}',
         color = 'blue',
         lw=2,
         linestyle=':')
plt.plot(X_fit, y_quad_fit, label=f'Quadratic (d=1), $R^2$={quadratic_r2:.2f}',
         color = 'red',
         lw=2,
         linestyle='-')
plt.plot(X_fit, y_cubic_fit, label=f'Cubic (d=1), $R^2$={cubic_r2:.2f}',
         color = 'green',
         lw=2,
         linestyle='--')

plt.xlabel('Overall quality of the house')
plt.ylabel('Sale price in U.S. dollars')
plt.legend(loc='upper left')
plt.show()

## ------------------ Dealing with nonlinear relationships using random forests 

# decision tree regression

from sklearn.tree import DecisionTreeRegressor
X = df[['Gr Liv Area']].to_numpy()
y = df['SalePrice'].to_numpy()
tree = DecisionTreeRegressor(max_depth=3)
tree.fit(X,y)

sort_idx = X.flatten().argsort()
lin_regplot(X[sort_idx], y[sort_idx], tree)
plt.xlabel('Living area above ground in square feet')
plt.ylabel('Sale pric e in U.S. dollars')
plt.show()

X = df[['Overall Qual']].to_numpy()
y = df['SalePrice'].to_numpy()
tree = DecisionTreeRegressor(max_depth=3)
tree.fit(X,y)

sort_idx = X.flatten().argsort()
lin_regplot(X[sort_idx], y[sort_idx], tree)
plt.xlabel('Overall quality of the house')
plt.ylabel('Sale price in U.S. dollars')
plt.show()

# random forest regression 

target = 'SalePrice'
features = df.columns[df.columns != target]
X = df[features].to_numpy()
y = df[target].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=123)

from sklearn.ensemble import RandomForestRegressor

forest = RandomForestRegressor(
    n_estimators=1000,
    criterion='squared_error',
    random_state=1,
    n_jobs=-1,
)

forest.fit(X_train, y_train)
y_train_pred = forest.predict(X_train)
y_test_pred = forest.predict(X_test)
mae_train = mean_absolute_error(y_train, y_train_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)
print(f'MAE train: {mae_train:.2f}')
print(f'MAE test: {mae_test:.2f}')

r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
print(f'$R^2$ train: {r2_train:.2f}')
print(f'$R^$ test: {r2_test:.2f}')

# residuals plots

x_max = np.max([np.max(y_train_pred), np.max(y_test_pred)])
x_min = np.min([np.min(y_train_pred), np.min(y_test_pred)])

fig, (ax1, ax2) = plt.subplots(1,2, figsize=(7,3), sharey=True)

ax1.scatter(y_test_pred, y_test_pred - y_test,
            c='limegreen', marker='s', edgecolor='white', label='Test data')
ax2.scatter(y_train_pred, y_train_pred - y_train,
            c='steelblue', marker='o', edgecolor='white', label='Training data')
ax1.set_ylabel('Residuals')

for ax in (ax1, ax2):
    ax.set_xlabel('Predicted values')
    ax.legend(loc='upper left')
    ax.hlines(y=0, xmin=x_min-100, xmax=x_max+100, color='black', lw=2)
plt.tight_layout()
plt.show()