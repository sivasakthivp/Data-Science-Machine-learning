#Importing the libraries
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd

#Importing the dataset
dataset=pd.read_csv ("C:\\Users\pradeepa.s\Downloads\student_ML_dataset\Dataset\Mall.csv")
x=dataset.iloc[:,[3,4]].values

#find the optional number of clusters using elbow method
from sklearn.cluster import KMeans
wcss=[]
#within cluster some of square
for i in range (1,20):
    #n_cluster=The number of clusters to form as well as the number of centroids to generate
    kmeans=KMeans(n_clusters= i, init='k-means++',random_state=0)
    kmeans.fit(x)
    wcss.append(kmeans.inertia_) #Sum of squared distances of samples to their closest cluster center.
plt.figure(dpi=300)
plt.plot(range(1,20),wcss)
plt.title("The Elbow method")
plt.xlabel("Number of clusters")
plt.ylabel("Wcss")
plt.show()


#Training the k_means model on the dataset
kmeans=KMeans(n_clusters=5,random_state=0)
y_kmeans=kmeans.fit_predict(x)      
kmeans.labels_         
kmeans.cluster_centers_

#Visualizing the clusters
plt.figure(dpi=300)
plt.scatter(x[:,0],x[:,1],c="brown")
#1 -> spending score
#0 -> annual income
plt.scatter(x[y_kmeans==0,0],x[y_kmeans==0,1],s=10, c="red",label="cluster1")
plt.scatter(x[y_kmeans==1,0],x[y_kmeans==1,1],s=10, c="blue",label="cluster2")
plt.scatter(x[y_kmeans==2,0],x[y_kmeans==2,1],s=10, c="green",label="cluster3")
plt.scatter(x[y_kmeans==3,0],x[y_kmeans==3,1],s=10, c="cyan",label="cluster4")
plt.scatter(x[y_kmeans==4,0],x[y_kmeans==4,1],s=10, c="magenta",label="cluster5")
plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],
            s=300,c="yellow",label="centroids")
plt.title("Clusters of customers")
plt.xlabel("Annual income")
plt.ylabel("Spending score")
plt.legend()
plt.show()