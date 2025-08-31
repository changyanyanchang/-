import torch
import torchvision
from torch.utils import data
from torchvision import transforms
from ycp import tools as ycp

ycp.use_svg_display()

# 通过ToTensor实例将图像数据从PIL类型变换成32位浮点数格式，
# 并除以255使得所有像素的数值均在0～1之间
trans = transforms.ToTensor()
mnist_train = torchvision.datasets.FashionMNIST(
    root="../data", train=True, transform=trans, download=True)
mnist_test = torchvision.datasets.FashionMNIST(
    root="../data", train=False, transform=trans, download=True)

print(len(mnist_train), len(mnist_test))
print(mnist_train[0][0].shape)
X, y = next(iter(data.DataLoader(mnist_train, batch_size=20)))
ycp.show_images(X.reshape(20, 28, 28), 2, 10, titles=ycp.get_fashion_mnist_labels(y))
batch_size = 256
train_iter = data.DataLoader(mnist_train, batch_size, shuffle=True,
                             num_workers=ycp.get_dataloader_workers())
timer = ycp.Timer()
for X, y in train_iter:
    continue
print(f'{timer.stop():.2f} sec')