#importing libraries
import numpy as np 
import matplotlib.pyplot as plt 
import pandas as pd  
  
#load dataset
dataset = pd.read_csv("C:/Users\mrsiv\Documents\Programs\Data Science\student_ML_dataset\student_ML_dataset\Dataset\Social_Network_Ads.csv")

x = dataset.iloc[:, [2, 3]].values  
y = dataset.iloc[:, 4].values  
  

#spliting the dataset
from sklearn.model_selection import train_test_split  
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, 
                                                    random_state = 0)  

#Feature scaling
from sklearn.preprocessing import StandardScaler  
sc = StandardScaler()  
x_train = sc.fit_transform(x_train)  
x_test = sc.transform(x_test) 
 

#Fitting Naive Bayes to the Training set  
from sklearn.naive_bayes import GaussianNB  
classifier = GaussianNB()  
classifier.fit(x_train, y_train) 

#Predicting the test set
y_pred = classifier.predict(x_test)  
y_pred

# Making the Confusion Matrix  
from sklearn.metrics import confusion_matrix  
cm = confusion_matrix(y_test, y_pred)  
cm

acc=(sum(np.diag(cm))/len(y_test))
acc   





#Visualizing the training set
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
plt.figure(dpi=300)
# Assuming X_set and y_set are defined earlier in your code
X_set, y_set = x_train, y_train  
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

#Setting Plot Limits and Labels:
plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
plt.title('Naive Bayes (Training set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()


#visualizing the test set

from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
plt.figure(dpi=300)
# Assuming X_set and y_set are defined earlier in your code
X_set, y_set = x_test, y_test  
# Mesh grid creation
X1, X2 = np.meshgrid(np.arange(start = X_set[:, 0].min() - 1, 
                               stop = X_set[:, 0].max() + 1, 
                               step = 0.01),
                     np.arange(start = X_set[:, 1].min() - 1, 
                               stop = X_set[:, 1].max() + 1, 
                               step = 0.01))

# Prediction and contour plot
Z = classifier.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape)
plt.contourf(X1, X2, Z, alpha = 0.5, cmap = ListedColormap(['red', 'green']))

# Scatter plot of the training set
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = [ListedColormap(['red', 'green']).colors[i]], label = j)

plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
plt.title('Naive Bayes (Test set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()