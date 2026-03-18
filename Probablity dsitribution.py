from scipy.stats import norm
import seaborn as sns
import numpy as np
data=np.arange(1,101,1)
data
data.mean()
data.std()

pdf = norm.pdf(data,loc=50.5,scale=28.87)
pdf
#probability density function - they are used to plot the values.
#loc = mean 
#scale=standard deviation.
sns.lineplot(pdf , color = 'green')




#Normal Cumulative Density Distribution
#cdf -> adding
#cdf=norm.cdf(data , loc = 50.5 , scale = 28.87)
#cdf
#sns.lineplot(cdf , color = 'black')


#problem [cumulative density function]
cdfn=norm(loc = 60 , scale = 15).cdf(84)
cdfn 
#with lower tail i.e less than 84 mark
prob=1-cdfn
prob#only upper tail i.e above 84 mark

#60 to 80 mark
val_60=norm(loc = 60 , scale = 15).cdf(60)
val_80=norm(loc = 60 , scale = 15).cdf(80)
prob=val_80-val_60
prob


#random normal distribution
data_normal = norm.rvs(size=100,loc=50.5,scale=28.87)#rvs -> random variants
data_normal
#random varient function
ax = sns.distplot(data_normal, #distance plot
                  bins=100, kde=True,color='green',hist_kws={'alpha':0.5})
ax.set(xlabel='Normal Distribution', ylabel='Frequency')





#Binomial Distribution
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom
pb = binom(n = 12, p = .25)
pb
x = np.arange(1,13)
x
pmf = pb.pmf(x)
pmf

#pmf -probability mass function
plt.figure(dpi=300)
plt.vlines(x ,0, pmf, colors='black', linestyles='-', lw=5)
#vertical lines
plt.ylabel('Probability')
plt.xlabel('Intervals')
plt.show()


#The PMF gives the probability of each number of successes in the
# binomial distribution.
#exactly 1 success in 12 trials.

#binomial Cumulative Density distribution
cdfb=binom(n = 12, p = 0.50).cdf(8)
cdfb
# ?% of chance for getting less than 8 correct answers
prob=1-cdfb 
prob#above 8

#4 to 8 correct answer
cdfl=binom(n = 12, p = 0.25).cdf(4)
cdfu=binom(n = 12, p = 0.25).cdf(8)

prob=cdfu-cdfl
prob


#random binomial distribution
data_binom = binom.rvs(n=12,p=0.25,size=10)
data_binom

#distance plot
ax = sns.distplot(data_binom,
                  bins=10,
                  kde=True,
                  #kernel density estimation.
                  color='skyblue',
                  hist_kws={"linewidth": 15,'alpha':1})
ax.set(xlabel='Binomial Distribution', ylabel='Frequency')



#The plot shows the probability of observing each number of events (from 1 to 10) within a fixed interval, given the average rate of 6 events per interval. 


#Poisson Distribution
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import poisson 
x = np.arange(1,11)
x
pmf = poisson.pmf(x,9)
pmf

plt.vlines(x ,0, pmf, colors='k', linestyles='-', lw=6)
plt.ylabel('Probability')
plt.xlabel('intervals')
plt.show()


#Poisson Cumulative Distribution

#If there are twelve cars crossing a bridge per minute on average, 
#find the probability of having seventeen or more cars crossing the bridge in
# a particular minute.

cdfp=poisson.cdf(17,mu=12) #lowertail---less than 17 cars in 1 mins
cdfp
prob=1-cdfp
prob #upper tail---above 17 cars in 1 mins

#17 to 20 cars
cdfpl=poisson.cdf(17,mu=12)

cdfpu=poisson.cdf(20,mu=12)

prob=cdfpu-cdfpl
prob


#random
#kde - paramater(type)
#kernel density estimation
data_poisson = poisson.rvs(mu=12, size=10)
data_poisson
plt.figure(dpi=300)
ax = sns.distplot(data_poisson,
                  bins=15,
                  kde=True,
                  color='skyblue',
                  hist_kws={"linewidth": 15,'alpha':1})
ax.set(xlabel='Poisson Distribution', ylabel='Frequency')