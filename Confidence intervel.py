import numpy as np
import pandas as pd

data = pd.read_csv("C:/Users\pradeepa.s\OneDrive\Documents\Desktop\DESKTOP\Desktop\IMAGECON TRAINING\ML IMAGECON\student_ML_dataset\Dataset\mba.csv")
confidence =0.95

#confidence level -> 0 to 1
n=len(data)
n
m=np.mean(data.workex)#mean value
m
st=np.std(data.workex)
st


al=1-(95/100)#alpha
al


cv=1-(al/2)#critical value
cv
##Z distribution 
# for whole population
import scipy.stats as stats
z=stats.norm.ppf(.97500)#z score
z

#percent point function
mg=z*(st/np.sqrt(n))
mg#margin of error
upperCI = m+mg
upperCI
lowerwCI =m-mg
lowerwCI

#ppf inverse
#another method
upperCI1=np.mean(data.workex)+stats.norm.ppf(0.975)*(st/np.sqrt(n))
upperCI1


