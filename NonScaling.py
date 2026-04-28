import numpy as np
from sklearn.linear_model import LinearRegression


x1=np.random.normal(5,1,100)
x2=np.random.normal(5000,1000,100)

y=2*x1+0.001*x2+np.random.normal(0,0.5,100)

X=np.column_stack((x1,x2))

model=LinearRegression()
model.fit(X,y)
print(model.coef_)