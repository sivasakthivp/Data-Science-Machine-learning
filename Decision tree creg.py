#importing the library
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset=pd.read_csv('C:/Users\pradeepa.s\OneDrive\Desktop\Desktop\IMAGECON TRAINING\ML IMAGECON\student_ML_dataset\Dataset\Position_Salaries.csv')
x=dataset.iloc[:,1:-1]
y=dataset.iloc[:,-1].values





#train the datset using decision tree regression model on the whole dataset
from sklearn.tree import DecisionTreeRegressor
regressor = DecisionTreeRegressor(criterion="squared_error", random_state=0)
regressor.fit(x,y)



#predicting a new result
regressor.predict([[8.6]])
regressor.predict([[6]])

pred_y=regressor.predict(x)
pred_y


regressor.score(x,y)



#Visualize the Decision Tree regression results(higher resolution)
import matplotlib.pyplot as plt
plt.scatter(x, y)
ax = plt.gca()
ax.ticklabel_format(style='plain', axis='y')
plt.scatter(x,y,color="red")
plt.plot(x,regressor.predict(x),color="blue")
plt.title("Decision Tree Regression")
plt.xlabel("position level")
plt.ylabel("salary")
plt.show()



#Visualize the Decision Tree regression results(higher resolution)
plt.scatter(x,y,color="red")
plt.plot(x,regressor.predict(x),color="blue")
plt.title("Decision Tree Regression")
plt.xlabel("position level")
plt.ylabel("salary")
plt.show()