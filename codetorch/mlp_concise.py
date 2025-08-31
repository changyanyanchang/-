import torch
from torch import nn
from d2l import torch as d2l
from ycp import tools as ycp

net = nn.Sequential(nn.Flatten(),
                    nn.Linear(784, 512),
                    nn.ReLU(),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Linear(256,10)
                   )

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)

net.apply(init_weights);
batch_size, lr, num_epochs = 512, 0.08, 50
loss = nn.CrossEntropyLoss(reduction='none')
trainer = torch.optim.SGD(net.parameters(), lr=lr)
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)
ycp.train_ch3(net, train_iter, test_iter, loss, num_epochs, trainer)
ycp.predict_ch3(net, test_iter)
ycp.evaluate_accuracy(net,test_iter)