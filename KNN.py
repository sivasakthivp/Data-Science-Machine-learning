#Import the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


#Dataset importing
dataset = pd.read_csv("D:/DESKTOP\Desktop\IMAGECON TRAINING\ML IMAGECON\student_ML_dataset\Dataset\Social_Network_Ads.csv")

x=dataset.iloc[:,[2,3]].values
x
y=dataset.iloc[:,-1].values


#Splitting dataset
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,
                                               random_state=0)



#Feature scaling
from sklearn .preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)



#algorithm fitting
from sklearn.neighbors import KNeighborsClassifier
classifier = KNeighborsClassifier(n_neighbors=5,metric="minkowski",p=2)
#classifier = KNeighborsClassifier(n_neighbors=5,metric="manhatton")
classifier.fit(x_train,y_train)
#neighbors -> number of neighbors(k value)
#k-value -> how many data i need to connect with them
##metric - minkowski
#p=2 -> euclidean
#p=1 -> manhatton

#predict the test set results
y_pred=classifier.predict(x_test)
y_pred

#Making the Confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred)
cm
acc=(sum(np.diag(cm))/len(y_test))
acc

#Another method
from sklearn import metrics
metrics.accuracy_score(y_test,y_pred)


#enumerate -> will do the iteration in order.

#Visualizing the Training set results
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
plt.figure(dpi=300)
# Assuming X_set and y_set are defined earlier in your code
X_set, y_set = x
# Mesh grid creation#create rectangular _train, y_train  grid
X1, X2 = np.meshgrid(np.arange(start = X_set[:, 0].min() - 1, 
                               stop = X_set[:, 0].max() + 1, 
                               step = 0.01),
                     np.arange(start = X_set[:, 1].min() - 1, 
                               stop = X_set[:, 1].max() + 1, 
                               step = 0.01))

# Prediction and contour plot#connecting lines or curve using points
Z = classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape)
plt.contourf(X1, X2, Z, alpha = 0.5, cmap = ListedColormap(['red', 'green']))

# Scatter plot of the training set#enumerate iterable
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = [ListedColormap(['red', 'green']).colors[i]], label = j)

plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
plt.title('K-NN Algorithm (Training set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()



from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
plt.figure(dpi=300)
# Assuming X_set and y_set are defined earlier in your code
X_set, y_set = x_test, y_test  
# Mesh grid creation#create rectangular grid
X1, X2 = np.meshgrid(np.arange(start = X_set[:, 0].min() - 1, 
                               stop = X_set[:, 0].max() + 1, 
                               step = 0.01),
                     np.arange(start = X_set[:, 1].min() - 1, 
                               stop = X_set[:, 1].max() + 1, 
                               step = 0.01))

# Prediction and contour plot#connecting lines or curve using points
Z = classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape)
plt.contourf(X1, X2, Z, alpha = 0.5, cmap = ListedColormap(['red', 'green']))

# Scatter plot of the training set#enumerate iterable
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = [ListedColormap(['red', 'green']).colors[i]], label = j)

plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
plt.title('K-NN Algorithm (Test set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()