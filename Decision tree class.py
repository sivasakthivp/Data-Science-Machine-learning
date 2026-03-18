import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#Importing the dataset
#dataset=pd.read_csv("C:\\Users\\pradeepa.s\\OneDrive\\Desktop\\Desktop\\IMAGECON TRAINING\\ML IMAGECON\\student_ML_dataset\\Dataset\\Iris_new.csv")

dataset=pd.read_csv("C:/Users\pradeepa.s\OneDrive\Documents\Desktop\DESKTOP\Desktop\IMAGECON TRAINING\ML IMAGECON\student_ML_dataset\Dataset\Iris_new.csv")
x=dataset.iloc[:,0:4].values
y=dataset.iloc[:,-1].values

#splitting the dataset into the training set and test set
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.30,random_state=0)
                                                                                                                                                                                            
#feature scaling
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.fit_transform(x_test)

#train the dataset using Decsion tree classification model
from sklearn.tree import DecisionTreeClassifier
classifier =DecisionTreeClassifier(criterion="entropy",random_state=0)
classifier.fit(x_train,y_train)


#predicting the test set results
y_pred=classifier.predict(x_test)
y_pred

#Making confusion matrix
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test,y_pred)
cm
acc=(sum(np.diag(cm))/len(y_test))
acc

feature_col=dataset
feature_col=feature_col.drop("spectype",axis=1)
#axis=1 -> column access
#axis=0 -> row access
#lets visualize the decision tree
from sklearn.tree import plot_tree
plt.figure(dpi=300)
dec_tree=plot_tree(decision_tree=classifier,max_depth=5,
                   feature_names=feature_col.columns,
                   class_names=['setosa',"vercicolor","virginica"],
                   filled=True,precision=1,rounded=True,fontsize=4)                
plt.show()


#Another method
from sklearn import tree
plt.figure(dpi=300)
tree.plot_tree(classifier,filled=True)
plt.show()
