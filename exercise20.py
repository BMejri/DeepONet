"""
    Nonlinear Operator Learning with DeepONet
    Author: Bochra Mejri 
    Lecture: Regularization Theory: From Functional Analysis to Machine Learning 
    Level: Master students
    University of Vienna - Jan 2026
"""

#https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# -----------------------------
# FEM 1D c-example 
# -----------------------------
def Forward(x, f, nele):
    """
        Example 1.1.1: c-example
        Solve -y"(s) + x(s) y(s) = f(s) for s in (0,1) with Dirichlet BCs y(0) = y(1) = 0
        Discretization using linear splines on a uniform grid of (nele + 1) nodes 
        Inputs: 
            x     : function - coefficient function x(s)
            f     : function - right-hand side f(s)
            nele  : int - number of elements  
        Outputs: 
            nodes : ndarray - mesh nodes in (0,1)    
            y     : ndarray - FEM solution at nodes y(s)  
    """
    # Mesh Parameters
    h = 1.0 / nele                                                 # element size
    nodes = np.linspace(0.0, 1.0, nele+1)                          # mesh points

    # Local matrices 
    Ke = (1.0/h) * np.array([[1.0, -1.0], [-1.0, 1.0]])             # local stiffness matrix 
    Me = (h/6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])               # local mass matrix 

    # Global matrices 
    K = np.zeros((nele+1, nele+1))                                  # stiffness matrix  
    M = np.zeros((nele+1, nele+1))                                  # mass matrix 
    F = np.zeros(nele+1)                                            # load vector
    
    # Assembly loop 
    for e in range(nele):
        smid = 0.5 * (nodes[e] + nodes[e+1])                        # midpoint
        K[e:e+2, e:e+2] += Ke
        M[e:e+2, e:e+2] += x(smid) * Me 
        F[e:e+2] += f(smid) * (h/2.0) * np.array([1.0, 1.0])

    # Solve system with Dirichlet BCs
    G = K + M 
    y_int = np.linalg.solve(G[1:-1, 1:-1], F[1:-1])
    y = np.hstack(([0.0], y_int, [0.0]))

    return nodes, y  

# -------------------
# Training data
# -------------------
""" 
    Each training sample consists of 
        Branch input : values of the function x(s) sampled at locations s  
        Trunk input  : spatial location s 
        Output       : solution y(s) evaluated at location s 

"""
branch_list = []                                                    # branch network encoder                                   
trunk_list = []                                                     # trunk network decoder            
output_list = []                                                    # combination of branch and trunk

# Smaples point in (0,1)
n_samples = 5                                                       # 5 branch network inputs 
s_samples = np.linspace(0,1,n_samples)                              # spatial locations s(l) 

for l in range(n_samples):
    x = lambda s: 1.0 + 0.5*np.sin(2*np.pi*l*s)                     # x(s_l) input 
    f = lambda s: 1.0                                               # load vector 
    
    nodes, y = Forward(x, f, nele=50)                               # y_l c-example solution output 

    x_samples = np.array([x(si) for si in s_samples])
    y_samples = np.interp(s_samples, nodes, y)

    for i, si in enumerate(s_samples):
        branch_list.append(x_samples)               
        trunk_list.append([si])                                      
        output_list.append([y_samples[i]])   
 
# -------------------
# PyTorch
# -------------------
# Convert to PyTorch tensors
branch_inputs = torch.tensor(np.array(branch_list), dtype=torch.float32)
trunk_inputs = torch.tensor(np.array(trunk_list), dtype=torch.float32)
outputs = torch.tensor(np.array(output_list), dtype=torch.float32)
# Refactor using Dataset
dataset = TensorDataset(branch_inputs, trunk_inputs, outputs)
# Refactor using DataLoader, Typical batch sizes: 16, 32, 64, 128
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# -------------------
# Build DeepONet
# -------------------
class DeepONet(nn.Module):
    def __init__(self, 
                 branch_in=n_samples,                               # number of sensors N_l 
                 trunk_in=1,                                        # spatial coordinate dimension 
                 hidden=20,                                         # hidden neurons N_k 
                 p=20):                                             # latent dimension N_j 
        super().__init__()
        self.branch_net = nn.Sequential(
            nn.Linear(branch_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, p)
        )
        self.trunk_net = nn.Sequential(
            nn.Linear(trunk_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, p)
        )
    def forward(self, u, y):
        b = self.branch_net(u)
        t = self.trunk_net(y)
        return torch.sum(b*t, dim=1, keepdim=True)
# create the network 
net = DeepONet()
print(net)
# Adam optimizer, lr: learning rate 
optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
# Mean Squared Error, regression loss
loss_fn = nn.MSELoss()

# -------------------
# Train DeepONET 
# -------------------
train_losses = []
epochs = 2000
for epoch in range(epochs):
    total_loss = 0
    for branch_batch, trunk_batch, out_batch in loader:
        optimizer.zero_grad()                                       # clear old gradients
        pred = net(branch_batch, trunk_batch)                       # compute prediction                            
        loss = loss_fn(pred, out_batch)                             # compute loss
        loss.backward()                                             # compute gradients: Backprop
        optimizer.step()                                            # update weights
        total_loss += loss.item()
    train_losses.append(total_loss / len(loader))
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.6f}")

plt.plot(train_losses)
plt.xlabel("Epoch")
plt.yscale("log")                                                   
# plt.ylabel("Loss (MSE)")
plt.title("DeepONet Training Loss")
plt.grid(True)
plt.show()

# -------------------
# Test Example 
# -------------------
x_test = lambda s: np.cos(2*np.pi*np.sqrt(2)*s) 
nodes, y_test = Forward(x_test, lambda s:1.0, nele=50)
y_samples = np.interp(s_samples, nodes, y_test)

with torch.no_grad():
    branch_input = torch.tensor(np.array([x_test(si) for si in s_samples])[None,:], dtype=torch.float32).repeat(len(s_samples),1)
    trunk_input = torch.tensor(s_samples[:,None], dtype=torch.float32)
    y_pred = net(branch_input, trunk_input).numpy()

plt.plot(s_samples, y_samples, 'b-', label='FEM solution')
plt.plot(s_samples, y_pred, 'r--', label='DeepONet')
plt.xlabel('s')
plt.ylabel('y(s)')
plt.legend()
plt.show()
