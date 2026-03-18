import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# get the dataset
dataset=pd.read_csv(r"C:\Users\mrsiv\Documents\Programs\Data Science\student_ML_dataset\student_ML_dataset\Dataset\Position_Salaries.csv")


X_l = dataset.iloc[:, 1].values # features set
y_p = dataset.iloc[:, -1].values


# change the dimension of y_p to 2D
y_p = y_p.reshape(-1,1)
X_l =X_l.reshape(-1,1)

# scale up x_l and y_p seperately to same dimension
from sklearn.preprocessing import StandardScaler 
# import the StandardScalar class from preprocessing model;
StdS_X = StandardScaler()
StdS_y = StandardScaler()
X_l = StdS_X.fit_transform(X_l)
y_p = StdS_y.fit_transform(y_p)


#the StandarScaler method takes in only 2D arrays.
#plot the data to have an idea about relationship between variables
plt.scatter(X_l, y_p, color = 'red') # plotting the training set
plt.title('Scatter Plot') # adding a tittle to our plot
plt.xlabel('Levels') # adds a label to the x-axis
plt.ylabel('Salary') # adds a label to the y-axis
plt.show()


# implement SVR
from sklearn.svm import SVR # import the model
regressor = SVR(kernel = 'rbf') 
regressor.fit(X_l, y_p) 
# fit the model on the data
# pediction with SVR
A=regressor.predict(StdS_X.transform([[6.5]]))
A
# Convert A to 2D
A = A.reshape(-1,1)
# Taking the inverse of the scaled value
A_pred = StdS_y.inverse_transform(A)
A_pred

#another method
# this transformation can be performed implicitly as follows
B_pred = StdS_y.inverse_transform(regressor.predict
                    (StdS_X.transform([[6.5]]))
                                  .reshape(-1,1))
B_pred
# Plotting SVR curve
# inverse the transformation to go back to the initial scale
