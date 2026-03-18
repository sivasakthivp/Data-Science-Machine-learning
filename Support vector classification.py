#Support vector classification
#SUPPORT VECTOR MACHINE
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#Import dataset
dataset = pd.read_csv("D:/DESKTOP\Desktop\IMAGECON TRAINING\ML IMAGECON\student_ML_dataset\Dataset\Social_Network_Ads.csv")

x=dataset.iloc[:,[2,3]]
y=dataset.iloc[:,-1]

#splitting Dataset
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,
                                               random_state=0)

#Feature Scaling
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)

#Training the SVM  model on the Training Set
from sklearn.svm import SVC
classifier =SVC(C=1,kernel="rbf",random_state=0,gamma=0.5)
classifier.fit(x_train,y_train)
#gamma ->hyperparameter which we have to set before training model.
# it decides that how much curvature we want in decision boundary.
#gamma is high -> more curvature
#gamma is low -> less curvature
#c is low ->less error
#c is high -> high error. 
#Predicting the test results
y_pred=classifier.predict(x_test)

#making the confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred)
cm
#Accuracy
acc=(sum(np.diag(cm))/len(y_test))
acc


#Visualizing training set
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
plt.figure(dpi=300)
# Assuming X_set and y_set are defined earlier in your code
X_set, y_set = x_train, y_train  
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
plt.title('SVM(Training set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()




#Visualizing training set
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
plt.title('SVM(Test set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()
