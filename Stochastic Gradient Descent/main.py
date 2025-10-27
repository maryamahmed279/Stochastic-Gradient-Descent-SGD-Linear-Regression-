# Stochastic Gradient Descent (SGD)
import functions as fn
#the dataset 
import pandas as pd
data=pd.read_csv('student_scores.csv')
data['Scores'] = pd.to_numeric(data['Scores'], errors='coerce')
data['Hours'] = pd.to_numeric(data['Hours'], errors='coerce')
#the features
x_train=data.Hours.values
print("The features :")
print(x_train)
#the target (label)
y_tarin=data.Scores.values
print("The lables'Target': ")
print(y_tarin)
#number of data train
m=len(x_train)
#intilize the weight and the bais with zeros value (intial values)
w=0
b=0
#the learing rate 0->1
alpha=0.01
iteration=int(input("Enter number of itiration : "))
#one sample at time   # stochastic (one sample at a time)
for i in range(iteration):
        idx = i % len(x_train)
        x=x_train[idx]
        y=y_tarin[idx]
        print(f"The values (x,y) : {x,y}")
        y_predected=fn.model(w,b,x)
        tw, tb=fn.grad_dec(w,alpha,y_predected,y,x,b)
        w=tw
        b=tb
        cost_function=fn.cost_function(y_predected,y)
        print(f"Iteration {i+1}: w={w:.4f}, b={b:.4f}, cost={cost_function:.4f}")