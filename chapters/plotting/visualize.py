import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap



def plot_decision_regions(X,y,classifier, test_idx=None, resolution=0.02, xlabel='', ylabel=''):
    # setup marker generator and color map
    markers = ('o','s','^','v','<')
    colors = ('red','blue','lightgreen', 'gray', 'cyan')
    cmap = ListedColormap(colors[:len(np.unique(y))])

    # plot the decision surface
    x1_min, x1_max = X[:,0].min() -1, X[:, 0].max() +1
    x2_min, x2_max = X[:,1].min() -1, X[:, 1].max() +1
    xx1, xx2 = np.meshgrid(np.arange(x1_min,x1_max, resolution),
                         np.arange(x2_min,x2_max, resolution))
    lab = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    lab = lab.reshape(xx1.shape)
    plt.contourf(xx1, xx2, lab, alpha=0.3, cmap=cmap)
    plt.xlim(xx1.min(), xx1.max())
    plt.ylim(xx2.min(), xx2.max())

    # plot class examples 
    for idx, cl in enumerate(np.unique(y)):
        plt.scatter(x=X[y==cl,0],
                    y=X[y==cl,1],
                    alpha=0.8,
                    c=colors[idx],
                    marker=markers[idx],
                    label=f'Class {cl}',
                    edgecolor='black')
    # Highlight test examples 
    if test_idx:
        # plot all examples
        X_test, y_test = X[test_idx, :], y[test_idx]
        plt.scatter(X_test[:,0], X_test[:,1], c='none', 
                    edgecolors='black', alpha=1.0,
                    linewidths=1,marker='o',s=100,label='Test set')

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.show()

# from plotnine import ggplot, aes, geom_tile, geom_point, labs, theme, guides, guide_legend
import pandas as pd

# def plot_decision_regions_plotnine(X, y, classifier, test_idx=None, resolution=0.02, xlabel='', ylabel=''):
#     # Create mesh grid
#     x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
#     x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
#     xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
#                            np.arange(x2_min, x2_max, resolution))
    
#     # Predictions on grid
#     lab = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
    
#     # Create dataframe for decision regions
#     df_region = pd.DataFrame({
#         'x1': xx1.ravel(),
#         'x2': xx2.ravel(),
#         'label': lab.astype(str)
#     })
    
#     # Create dataframe for actual points
#     df_points = pd.DataFrame({
#         'x1': X[:, 0],
#         'x2': X[:, 1],
#         'label': y.astype(str),
#         'is_test': False
#     })

#     if test_idx is not None:
#         df_points.loc[test_idx, 'is_test'] = True
    
#     # Plot with plotnine
#     p = (ggplot()
#          + geom_tile(aes(x='x1', y='x2', fill='label'), data=df_region, alpha=0.3)
#          + geom_point(aes(x='x1', y='x2', color='label'), data=df_points[~df_points['is_test']], size=2)
#          + geom_point(aes(x='x1', y='x2'), data=df_points[df_points['is_test']], 
#                       shape='o', size=4, fill='none', color='black', stroke=1)
#          + labs(x=xlabel, y=ylabel, color="Class", fill="Region")
#          + theme(figure_size=(6, 5))
#          + guides(color=guide_legend(title="Class"), fill=guide_legend(title="Region"))
#         )
    
#     return p


# utils/plotting.py
import matplotlib_inline.backend_inline

class PlotConfig:
    @staticmethod
    def enable_svg():
        matplotlib_inline.backend_inline.set_matplotlib_formats('svg')

    @staticmethod
    def enable_png():
        matplotlib_inline.backend_inline.set_matplotlib_formats('png')


import matplotlib.patheffects as PathEffects 
def plot_projection(x, colors):
    f = plt.figure(figsize=(8, 8))
    ax = plt.subplot(aspect='equal')
    for i in range(10):
        plt.scatter(x[colors==i, 0],
                    x[colors == i, 1])
    for i in range(10):
        xtext, ytext = np.median(x[colors==i, :], axis=0)
        txt = ax.text(xtext, ytext, str(i), fontsize=24)
        txt.set_path_effects([
            PathEffects.Stroke(linewidth=5, foreground='w'),
            PathEffects.Normal()
        ])