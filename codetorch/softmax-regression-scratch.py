import torch
from IPython import display
from ycp import tools as ycp

batch_size = 256
train_iter, test_iter = ycp.load_data_fashion_mnist(batch_size)
num_inputs = 784
num_outputs = 10

W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True)
b = torch.zeros(num_outputs, requires_grad=True)
X = torch.normal(0, 1, (2, 5))
X_prob = ycp.softmax(X)
print(X_prob, X_prob.sum(1))
y = torch.tensor([0, 2])
y_hat = torch.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
print(y_hat[[0, 1], y])
print(ycp.cross_entropy(y_hat,y))
print(ycp.accuracy(y_hat, y) / len(y))
