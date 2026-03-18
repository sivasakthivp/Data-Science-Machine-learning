#Random Forest Regression

#Importing The Libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#import the dataset
dataset=pd.read_csv("C:/Users\Ranjith\Desktop\IMAGECON\DATASETS/position_salaries-1.csv")
x=dataset.iloc[:,1:-1].values
y=dataset.iloc[:,-1].values



#Training the random forest regression model on the whole dataset
from sklearn.ensemble import RandomForestRegressor
regressor=RandomForestRegressor(n_estimators=10,random_state=0)
regressor.fit(x,y)

#Predicting a new result
regressor.predict([[7.6]])
regressor.score(x,y)








#Visualizing the random forest regression results (Higher Resolution)
x_grid=np.arange(min(x),max(x),0.1)
x_grid=x_grid.reshape(len(x_grid),1)
plt.figure(dpi=300)
plt.scatter(x,y,color="red")
plt.plot(x_grid,regressor.predict(x_grid),color="blue")
plt.xlabel("position level")
plt.ylabel("salary")
plt.show()


from sklearn import tree
plt.figure(dpi=300)
tree.plot_tree (regressor.estimators_[0],filled=True);
plt.show()