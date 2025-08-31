import torch
from torch import nn
from ycp import tools as ycp
from d2l import torch as d2l
batch_size = 256
train_iter, test_iter = ycp.load_data_fashion_mnist(batch_size)
net = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
net.apply(ycp.init_weights)
loss = nn.CrossEntropyLoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=0.1)
num_epochs = 10
ycp.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)
print(ycp.evaluate_accuracy(net, test_iter))