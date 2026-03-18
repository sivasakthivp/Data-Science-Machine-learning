#import the dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#Importing the dataset
dataset=pd.read_csv("C:\\Users\pradeepa.s\Downloads\student_ML_dataset\Dataset\Mall.csv")
x=dataset.iloc[:,[3,4]].values


#Find the optimal number of clusters using dendrogram
import scipy.cluster.hierarchy as sch
plt.figure(dpi=300)
dendogram =sch.dendrogram(sch.linkage(x,method="centroid"))
plt.title('dendrogram')
plt.xlabel("customers")
plt.ylabel("Euclidean distance")
plt.show()

#Training the hierarchical clustering model on the dataset
from sklearn.cluster import AgglomerativeClustering
hc=AgglomerativeClustering(n_clusters=5,metric="euclidean",linkage="ward")
y_hc=hc.fit_predict(x)


#Visualize the clusters
plt.figure(dpi=300)
plt.scatter(x[y_hc==0,0],x[y_hc==0,1],s=100 , c="red", label="cluster 1")
plt.scatter(x[y_hc==1,0],x[y_hc==1,1],s=100 , c="green", label="cluster 2")
plt.scatter(x[y_hc==2,0],x[y_hc==2,1],s=100 , c="blue", label="cluster 3")
plt.scatter(x[y_hc==3,0],x[y_hc==3,1],s=100 , c="cyan", label="cluster 4")
plt.scatter(x[y_hc==4,0],x[y_hc==4,1],s=100 , c="magenta", label="cluster 5")
plt.title("cluster of customers")
plt.xlabel("Annual Income")
plt.ylabel("Spending score")
plt.legend()
plt.show()
