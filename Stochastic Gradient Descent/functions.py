#the linear regression modle 
#get predected value
def model(w,b,x):
    f=w*x+b
    return f
#make the cost function 
#the need to be minimized the error 
#the summtion of all of them 
def cost_function(m,f,y_true):
    j=0
    for i in range(m):
        j+=(f-y_true)**2
    j=(1/2*m)*j
    return j
#the each value
def cost_function(f,y_true):
    j=0.5*(f-y_true)**2
    return j
#make the gradient decent function
#to make the simultaneausly changes in w and b
def grad_dec(w,aplha,f,y_true,x,b):
    w_temp=w-aplha*(f-y_true)*x
    b_temp=b-aplha*(f-y_true)
    return w_temp,b_temp
