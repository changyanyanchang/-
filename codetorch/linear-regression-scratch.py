import torch
from ycp import tools as ycp
true_w=torch.tensor([2,-3.6])
true_b=4.5
features,labels=ycp.synthetic_data(true_w ,true_b,10000000)
print('features:', features[0],'\nlabel:', labels[0])
batch_size = 1000

for X, y in ycp.data_iter(batch_size, features, labels):
    print(X, '\n', y)
    break
w = torch.normal(0, 0.01, size=(2,1), requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.001
num_epochs = 100
net = ycp.linreg
loss = ycp.squared_loss
for epoch in range(num_epochs):
    for X, y in ycp.data_iter(batch_size, features, labels):
        l = loss(net(X, w, b), y)  # X和y的小批量损失
        # 因为l形状是(batch_size,1)，而不是一个标量。l中的所有元素被加到一起，
        # 并以此计算关于[w,b]的梯度
        l.sum().backward()
        ycp.sgd([w, b], lr, batch_size)  # 使用参数的梯度更新参数
    with torch.no_grad():
        train_l = loss(net(features, w, b), labels)
        print(f'epoch {epoch + 1}, loss {float(train_l.mean()):f}')
print(f'w的估计误差: {true_w - w.reshape(true_w.shape)}')
print(f'b的估计误差: {true_b - b}')