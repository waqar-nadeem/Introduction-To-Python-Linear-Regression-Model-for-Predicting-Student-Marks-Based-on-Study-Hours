import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import  train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
data={"Hours":[1,2,3,4,5,6,7,8,9,10], "Marks":[20,25,30,35,40,50,55,60,80,90]}
df=pd.DataFrame(data)
df
plt.scatter(df['Hours'], df['Marks'])
plt.xlabel('Hours')
plt.title('Study Hours vs Marks')
plt.ylabel('Marks')
plt.show()  
x=df[['Hours']]
y=df['Marks']
X_train, X_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=0)
model=LinearRegression()
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
print("Predicted Marks:", y_pred)
print("Actual Marks:", y_test)
mse=mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)
hours=[[3]]
predicted_marks=model.predict(hours)
print("Predicted Marks:", predicted_marks)
