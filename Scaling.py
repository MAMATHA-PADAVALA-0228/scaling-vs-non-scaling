import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing  import StandardScaler

x1=np.random.normal(5,1,100)
x2=np.random.normal(5000,1000,100)

y=2*x1+0.001*x2+np.random.normal(0,0.5,100)

X=np.column_stack((x1,x2))

scaler = StandardScaler()
x_scaled  = scaler.fit_transform(X)

model=LinearRegression()
model.fit(x_scaled,y)
print(model.coef_)