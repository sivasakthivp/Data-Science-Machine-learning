
# Logistic Regression
# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing the dataset
dataset = pd.read_csv(r"C:\Users\mrsiv\Documents\Programs\Data Science\student_ML_dataset\student_ML_dataset\Dataset\Social_Network_Ads.csv")

X = dataset.iloc[:, [2,3]].values
y = dataset.iloc[:,-1].values


# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X = sc.fit_transform(X)
X

# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, 
                            train_size = 0.80, random_state = 0)



# Training the Logistic Regression model on the Training set
from sklearn.linear_model import LogisticRegression
classifier = LogisticRegression()
classifier.fit(X_train, y_train)


# Predicting the Test set results
y_pred = classifier.predict(X_test)
y_pred

classifier.score(X_train, y_train) 
classifier.score(X_test, y_test) 


# Making the Confusion Matrix
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)

acc=(sum(np.diag(cm))/len(y_test))
acc

# Classification Report
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

#another method to find the accuracy
from sklearn import metrics 
metrics.accuracy_score(y_test, y_pred)

#Visualizing training set
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
plt.figure(dpi=300)
# Assuming X_set and y_set are defined earlier in your code
X_set, y_set = X_train, y_train  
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
plt.title('Logistic Regression (Training set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()




#Visualizing test set
from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
plt.figure(dpi=300)
# Assuming X_set and y_set are defined earlier in your code
X_set, y_set = X_test, y_test  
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

# Scatter plot of the test set
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(X_set[y_set == j, 0], X_set[y_set == j, 1],
                c = [ListedColormap(['red', 'green']).colors[i]], label = j)

plt.xlim(X1.min(), X1.max())
plt.ylim(X2.min(), X2.max())
plt.title('Logistic Regression (Test set)')
plt.xlabel('Age')
plt.ylabel('Estimated Salary')
plt.legend()
plt.show()





