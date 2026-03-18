# Polynomial Regression
# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing the dataset
dataset = pd.read_csv(r"C:\Users\mrsiv\Documents\Programs\Data Science\student_ML_dataset\student_ML_dataset\Dataset\Position_Salaries.csv")
dataset
X = dataset.iloc[:, 1:-1].values
X
y = dataset.iloc[:, -1].values
y
plt.scatter(X,y)

# Training the whole dataset in Linear Regression model 
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(X, y)
# Linear Regression prediction
lin_reg.predict([[6.5]])

# lets check with Linear Regression results
plt.scatter(X, y, color = 'red')
plt.plot(X, lin_reg.predict(X), color = 'blue')
plt.show()

#normal number conversion

import matplotlib.pyplot as plt
plt.scatter(X, y)
ax = plt.gca()
ax.ticklabel_format(style='plain', axis='y')
plt.scatter(X, y, color = 'red')
plt.plot(X, lin_reg.predict(X), color = 'blue')
plt.show()

# Training the whole dataset in Polynomial Regression model 
from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree = 7) 
X_poly = poly_reg.fit_transform(X)

from sklearn.linear_model import LinearRegression
lin_reg_2 = LinearRegression()
lin_reg_2.fit(X_poly, y)
lin_reg_2.predict([[6.5]])#it shows the error

# Polynomial Regression prediction
lin_reg_2.predict(poly_reg.fit_transform([[6.5]]))

# lets visualise the  Polynomial Regression results
#gca --get current axes
import matplotlib.pyplot as plt
plt.scatter(X, y)
ax = plt.gca()
ax.ticklabel_format(style='plain', axis='y')
plt.scatter(X, y, color = 'red')
plt.plot(X, lin_reg_2.predict(poly_reg.fit_transform(X)), color = 'blue')
plt.show()