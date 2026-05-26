
import pandas as pd

class DayUtils:
    """
    Utility class for working with calendar days in a time series DataFrame.
    """
    
    @staticmethod
    def get_unique_days(df, datetime_index=True):
        """
        Return unique calendar days in the dataset and print basic info.
        """
        if datetime_index:
            dt = df.index
        else:
            dt = pd.to_datetime(df['date'])
        
        unique_days = pd.Series(dt.date).unique()
        
        # Print basic info
        if len(unique_days) > 0:
            print(f"Start day: {unique_days[0]}")
            print(f"End day: {unique_days[-1]}")
            print(f"Total unique days: {len(unique_days)}")
        else:
            print("No unique days found.")
        
        return unique_days
    

    @staticmethod
    def select_days(df, start=0, end=None, datetime_index=True):
        """
        Select rows corresponding to first N unique days, or from start:end.
        """
        unique_days = DayUtils.get_unique_days(df, datetime_index)
        if end is None:
            end = len(unique_days)
        selected_days = unique_days[start:end]
        
        if datetime_index:
            mask = pd.Series(df.index.date, index=df.index).isin(selected_days)
        else:
            mask = pd.Series(pd.to_datetime(df['date']).dt.date, index=df.index).isin(selected_days)
        
        return df[mask]

import matplotlib.pyplot as plt
import matplotlib.cm as cm

def plot_clusters(X, y_km, km, title="KMeans Clustering"):
    n_clusters = km.n_clusters
    cmap = cm.get_cmap('tab20', n_clusters)  # old API, works in your version
    
    for i in range(n_clusters):
        plt.scatter(X[y_km == i, 0], X[y_km == i, 1],
                    s=50,
                    color=cmap(i),
                    edgecolor='black',
                    label=f'Cluster {i+1}')
    
    plt.scatter(km.cluster_centers_[:, 0],
                km.cluster_centers_[:, 1],
                s=250, marker='*',
                c='red', edgecolor='black',
                label='Centroids')
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.legend(scatterpoints=1, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid()
    plt.tight_layout()
    plt.show()







# df = pd.read_csv(r'data/tickers/datasetTickers.csv', parse_dates=[0],index_col=0)

# df.head(2).to_numpy()

# min_val = df['minute_of_day'].min()
# max_val = df['minute_of_day'].max()
# print(min_val, max_val)

# excludeL_tickers = ['CL', 'GC']

# cols_to_keep = [
#     col for col in df.columns
#     if(
#         (col.endswith('_Volume') and not any(col.startswith(t) for t in excludeL_tickers)) or
#         col in ['date', 'time_only', 'hour', 'minute', 'minute_of_day']
#     )
# ]

# df_filtered =df[cols_to_keep]

# df_filtered.to_csv(r'data/tickers/VolumeData.csv', index=True)\




import matplotlib.pyplot as plt
from plotting.visualize import PlotConfig
# PlotConfig.enable_svg()
PlotConfig().enable_png()



df = pd.read_csv(r'data/tickers/VolumeData.csv', parse_dates=[0],index_col=0)
days = DayUtils.get_unique_days(df)
df_subset = DayUtils.select_days(df,start=0,end=11)


X = df_subset[['minute_of_day','ES_Volume']].to_numpy()

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X = scaler.fit_transform(X)


plt.scatter(X[:,0],X[:,1],
            c='white',
            marker='o',
            edgecolor='black',
            s=50)
plt.xlabel('Minute of day')
plt.ylabel('ES_Volume')
plt.grid()
plt.tight_layout()
plt.show()


from sklearn.cluster import KMeans

distortions = []
for i in range(1,10,1):
    km = KMeans(n_clusters=i,
                init='k-means++',
                n_init=10,
                max_iter=300,
                tol=1e-04,
                random_state=0)

    y_km = km.fit_predict(X)
    distortions.append(km.inertia_)
    plot_clusters(X, y_km, km)

plt.plot(range(1,10), distortions, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('Distortion')
plt.tight_layout()
plt.show()

