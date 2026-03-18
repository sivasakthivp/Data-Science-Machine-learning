# Logistic Regression with Cross-Validation

# Importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
dataset = pd.read_csv("D:/DESKTOP\Desktop\IMAGECON TRAINING\ML IMAGECON\student_ML_dataset\Dataset\Social_Network_Ads.csv")
X = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, -1].values

# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X = sc.fit_transform(X)

# Apply Cross-Validation before splitting
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, KFold

model = LogisticRegression()
kfold = KFold(n_splits=10, shuffle=True, random_state=0)
cv_scores = cross_val_score(model, X, y, cv=kfold, scoring='accuracy')

print("Cross-Validation Accuracy Scores:", cv_scores)

# Now proceed with train-test split and visualization
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.80, random_state=0)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Confusion matrix & metrics
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Accuracy
from sklearn import metrics
print("Test Set Accuracy:", metrics.accuracy_score(y_test, y_pred))# Logistic Regression with Cross-Validation

# Importing libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
dataset = pd.read_csv("D:/DESKTOP\Desktop\IMAGECON TRAINING\ML IMAGECON\student_ML_dataset\Dataset\Social_Network_Ads.csv")
X = dataset.iloc[:, [2, 3]].values
y = dataset.iloc[:, -1].values

# Feature Scaling
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X = sc.fit_transform(X)

# Apply Cross-Validation before splitting
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, KFold

model = LogisticRegression()
kfold = KFold(n_splits=10, shuffle=True, random_state=0)
cv_scores = cross_val_score(model, X, y, cv=kfold, scoring='accuracy')

print("Cross-Validation Accuracy Scores:", cv_scores)

# Now proceed with train-test split and visualization
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.80, random_state=0)

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Confusion matrix & metrics
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Accuracy
from sklearn import metrics
print("Test Set Accuracy:", metrics.accuracy_score(y_test, y_pred))