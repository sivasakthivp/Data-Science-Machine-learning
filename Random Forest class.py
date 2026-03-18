import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset=pd.read_csv("C:\\Users\\pradeepa.s\\OneDrive\\Desktop\\Desktop\\IMAGECON TRAINING\\ML IMAGECON\\student_ML_dataset\\Dataset\\Iris_new.csv")
x=dataset.iloc[:,0:4].values
y=dataset.iloc[:,-1].values

#splitting the dataset 
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,
                                               random_state=0)

#Feature scaling
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)


#train the random forest classification model on the training set
from sklearn.ensemble import RandomForestClassifier
classifier=RandomForestClassifier(n_estimators=10,criterion="gini",
                                  random_state=0)

#n_estimator -> number of trees
classifier.fit(x_train,y_train)

#Predicting the test set results
y_pred=classifier.predict(x_test)
y_pred

dataset.columns

#making the confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred)
print(cm)

acc=(sum(np.diag(cm))/len(y_test))
acc

feature_col=dataset
feature_col=feature_col.drop("spectype",axis=1)

#visualization
from sklearn import tree
plt.figure(dpi=300)
tree.plot_tree(classifier.estimators_[4],feature_names=feature_col.columns,
   class_names=["setosa","vercicolor","verginica"],filled=True,fontsize=4)

plt.show()