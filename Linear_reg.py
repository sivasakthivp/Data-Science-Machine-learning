# Simple Linear Regression

# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt#for plotting
import pandas as pd


# Importing the dataset
dataset = pd.read_csv(r"C:\Users\mrsiv\Documents\Programs\Data Science\student_ML_dataset\student_ML_dataset\Dataset\Salary_Data.csv")
dataset

X = dataset.iloc[:,0:1].values
y = dataset.iloc[:,-1].values



'''[:,]->col
[,:] -> row
'''
                       
# Splitting the dataset into the Training set and Test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                test_size = 0.25,random_state=0)




# Training the Simple Linear Regression model on the Training set
from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
#trained model 
regressor.fit(X_train, y_train)

 
regressor.intercept_#c
regressor.coef_#m value
pred_y=9360.26128619*(2)+26777.391341197632
pred_y
#Y=MX+C

# Predicting the Test set results
y_pred = regressor.predict(X_test)
y_pred


#score -> train 
regressor.score(X_test, y_test)

regressor.score(X_train, y_train)




2
# Visualising the Training set results
plt.figure(dpi=300) #depth point intensity
plt.scatter(X_train, y_train, color = 'red')
plt.plot(X_train, regressor.predict(X_train), color = 'blue')
# plt.scatter(X_train, regressor.predict(X_train), color = 'blue')
plt.title('Salary vs Experience (Training set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()


# Visualising the Test set results
plt.figure(dpi=300)
plt.scatter(X_test, y_test, color = 'red')
plt.plot(X_test, regressor.predict(X_test), color = 'blue')
plt.title('Salary vs Experience (Test set)')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.show()





#actual-predicted
#Linear regression performance calculation
from sklearn.metrics import r2_score

r2_score(y_test,y_pred)






#above 0.7 -> linear line correct
#below 0.7 -> not correct  

####Mean Squared Error (MSE)####
#Mean Squared Error represents the average of the squared difference between 
#the original and predicted values in the data set. 
#It measures the variance of the residuals.
from sklearn.metrics import mean_squared_error
mean_squared_error(y_test,y_pred)

####Root Mean Squared Error (RMSE)####xx
#Root Mean Squared Error is the square root of Mean Squared error. 
#It measures the standard deviation of residuals.
np.sqrt(mean_squared_error(y_test,y_pred))

####Mean Absolute Error (MAE)####
#The Mean absolute error represents the average of the absolute difference between 
#the actual and predicted values in the dataset. 
#It measures the average of the residuals in the dataset.
from sklearn.metrics import mean_absolute_error
mean_absolute_error(y_test,y_pred)




# Calculation of Explained Variance
#The dataset is divided into 25 subsets, 
#and the model is trained 25 times, 
#each time using a different subset as the test set and 
#the remaining data as the training set.
from sklearn.model_selection import cross_val_score
print(cross_val_score(regressor,X,y,cv=28, 
                     scoring="explained_variance").mean())






# Calculation of Bias & Variance
#pip install mlxtend.
from mlxtend.evaluate import bias_variance_decomp
mse, bias, variance = bias_variance_decomp(regressor,
         X_train, y_train, X_test, y_test,
 loss='mse', num_rounds=5, random_seed=123)
print("Average Bias : ", bias)
print("Average Variance : ", variance)


#High Bias, Low Variance:underfitting
#low bias,high variance:overfitting