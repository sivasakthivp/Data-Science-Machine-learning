
import numpy as np
data=np.array([10,20,30,45,12,8,1])



#kfold
from sklearn.model_selection import KFold

Kfold= KFold(n_splits=7,shuffle=False,random_state=None)

for train,test in Kfold.split(data):
    print('train: %s test: %s'%(data[train],data[test]))












#RepeatedKFold   
from sklearn.model_selection import RepeatedKFold

RKfold = RepeatedKFold(n_splits=7, n_repeats=3, random_state=None)

for train,test in RKfold.split(data):
    print('train: %s test: %s'%(data[train],data[test]))
    

















#StratifiedKFold #similar proportion
#based on linear format(x,y)combo

X = np.array([10, 20, 30, 45, 12, 8, 1])
Y = np.array([0, 0, 1, 1, 0, 0, 0])

from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=2, random_state=0, shuffle=True)

for train_index, test_index in skf.split(X, Y):
  X_train, X_test = X[train_index], X[test_index]
  y_train, y_test = Y[train_index], Y[test_index]
  
  # Print the training and testing data splits for each fold
  print("Fold:")
  print("  X_train:", X_train)
  print("  y_train:", y_train)
  print("  X_test:", X_test)
  print("  y_test:", y_test)
  
















#LeaveOneOut
from sklearn.model_selection import LeaveOneOut
loo = LeaveOneOut()

for train,test in loo.split(data):
    print('train: %s test: %s'%(data[train],data[test]))
     
    
#LeavePOut   
from sklearn.model_selection import LeavePOut
data=np.array([10,20,30,45,12,8,1])
lpo = LeavePOut(p=3)
for train,test in lpo.split(data):
    print('train: %s test: %s'%(data[train],data[test]))
    
    
    