import pandas as pd
from math import sqrt
import numpy as np 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,accuracy_score

df=pd.read_csv("loan_data.csv")

#Data Analysis
print("Average income: ",df["income"].mean())
print("Highest income: ",df["income"].max())
print("Lowest income: ",df["income"].min())
high_credit=df["credit_score"].max()
high_credit_customer=df[df["credit_score"]==high_credit]
print("Highest credit:\n", high_credit_customer)

low_credit=df["credit_score"].min()
low_credit_customer=df[df["credit_score"]==low_credit]
print("Lowest credit:\n", low_credit_customer)

approved=0
rejected=0
for i in df["result"]:
    if i==1:
        approved+=1
    else:
        rejected+=1
print(f"Approval loan count:{approved}")
print(f"Rejected loan count:{rejected}")

# Conditions
for i in range(len(df)):
    if df["credit_score"][i]>=700:
        print("No issue for ",df["name"][i])
    else:
        print("Low credit (minimum 700 required) for ",df["name"][i])

for i in range(len(df)):
    if df["income"][i]>=50000:
        print(df["name"][i]," is a premium customer")
    else:
        print(df["name"][i]," is not a premium customer")
# Statistics using both numpy and pandas
# pandas
print("Mean:",df["income"].mean())
print("Variance:",df["income"].var())
print("Standard deviation:",df["income"].std())

#numpy
print("Mean:",np.mean(df["income"]))
print("Variance:",np.var(df["income"]))
print("Standard deviation:",np.std(df["income"]))

# training
X=df[["income","credit_score","age","loan_amount"]]
y=df["result"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
new_customer=pd.DataFrame({
    "income":[60000],
    "credit_score": [750]	,
    "age": [30],
    "loan_amount":[350000]
})

#Linear regression
model1=LinearRegression()
model1.fit(X_train,y_train)
p1=model1.predict(new_customer)
s1=model1.score(X_test,y_test)
y_pred1=model1.predict(X_test)
print("Score: ",s1)
print("Prediction: ",p1)  
print("MSE: ",mean_squared_error(y_test,y_pred1))
print("MAE: ",mean_absolute_error(y_test,y_pred1))
print("R2 score: ",r2_score(y_test,y_pred1))
rmse=sqrt(mean_squared_error(y_test,y_pred1))
print("RMSE: ", rmse)
#Classification alg 
# # Logistic Regression Model
model2=LogisticRegression()
model2.fit(X_train,y_train)
p2=model2.predict(new_customer)
y_pred2=model2.predict(X_test)
s2=accuracy_score(y_test,y_pred2)
if p2[0]==0:
    print("Loan rejected")
else:
    print("Loan approved") 
print("Accuracy: ",s2)
print("\n")

# KNN
model3=KNeighborsClassifier(n_neighbors=3)
model3.fit(X_train,y_train)
p3=model3.predict(new_customer)
y_pred3=model3.predict(X_test)

if p3[0]==0:
    print("Loan rejected")
else:
    print("Loan approved") 
s3=accuracy_score(y_test,y_pred3)
print("Accuracy: ",s3)
print("\n")

# Decision tree
model4=DecisionTreeClassifier(max_depth=3,random_state=42)
model4.fit(X_train,y_train)
p4=model4.predict(new_customer)
y_pred4=model4.predict(X_test)

if p4[0]==0:
    print("Loan rejected")
else:
    print("Loan approved") 
s4=accuracy_score(y_test,y_pred4)
print("Accuracy: ",s4)
print("\n")

# Random forest
model5=RandomForestClassifier(n_estimators=100,random_state=42)
model5.fit(X_train,y_train)
p5=model5.predict(new_customer)
y_pred5=model5.predict(X_test)

if p5[0]==0:
    print("Loan rejected")
else:
    print("Loan approved") 
s5=accuracy_score(y_test,y_pred5)
print("Accuracy: ",s5)
print("\n")

#SVM
model6=SVC()
model6.fit(X_train,y_train)
p6=model6.predict(new_customer)
y_pred6=model6.predict(X_test)

if p6[0]==0:
    print("Loan rejected")
else:
    print("Loan approved") 
s6=accuracy_score(y_test,y_pred6)
print("Accuracy: ",s6)
print("\n")

#best algorithm
if s2>=s3 and s2>=s4 and s2>=s5 and s2>=s6:
    print("Logistic Regression is best with accuracy: ",s2)
elif s3>=s4 and s3>=s5 and s3>=s6:
    print("KNN is best with accuracy: ",s3)
elif s4>=s5 and s4>=s6:
    print("Decision Tree is best with accuracy: ",s4)
elif s5>=s6:
    print("Random forest is best with accuracy: ",s5)
else:
    print("SVM is best with accuracy: ",s6)
