# chapter 14: Classifying Images with Deep Convolution Neural Networks
import time
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt 
from plotting.visualize import PlotConfig
PlotConfig.enable_svg()


# ------------The Building blocks of CNNs

# Understanding CNNs and feature hierarchies

# Performing discrete convolutions 

# Discrete convolutions in one dimention

# Padding inputs to control the size of the output feature maps

# Determining the size of the convolution output

import numpy as np 

def conv1d(x, w, p=0, s=1):
    w_rot = np.array(w[::-1])
    x_padded = np.array(x)
    if p > 0:
        zero_pad = np.zeros(shape=p)
        x_padded = np.concatenate([zero_pad, x_padded, zero_pad])
    res =[]
    for i in range(0, int((len(x_padded) - len(w_rot))) +1, s):
        res.append(np.sum(x_padded[i:i+w_rot.shape[0]] * w_rot))
    return np.array(res)

x = [1, 3, 2, 4, 5, 6, 1, 3]
w = [1, 0, 3, 1, 2]
print('Conv1d Implementation:', conv1d(x, w, p=2, s=1))
print('Numpy Results:', np.convolve(x, w, mode='same'))

# Performing a discrete convolution in 2d

import scipy.signal

def conv2d(X, W, p =(0,0), s=(1,1)):
    W_rot = np.array(W)[::-1,::-1]
    X_orig = np.array(X)
    n1 = X_orig.shape[0] + 2*p[0]
    n2 = X_orig.shape[1] + 2*p[1]
    X_padded = np.zeros(shape=(n1,n2))
    X_padded[p[0]:p[0]+X_orig.shape[0],
             p[1]:p[1]+X_orig.shape[1]] = X_orig
    res = []
    for i in range(0, int((X_padded.shape[0] - W_rot.shape[0])/s[0])+1, s[0]):
        res.append([])
        for j in range(0, int((X_padded.shape[1] - W_rot.shape[1])/s[1])+1, s[1]):
            X_sub = X_padded[i:i+W_rot.shape[0], j:j+W_rot.shape[1]]
            res[-1].append(np.sum(X_sub * W_rot))
    return(np.array(res))

X = [
    [1, 3, 2, 4],
    [5, 6, 1, 3],
    [1, 2, 0, 2],
    [3, 4, 3, 2]
]

W = [
    [1, 0, 3],
    [1, 2, 1],
    [0, 1, 1]
]

print('Conv2d Implementation:\n', conv2d(X, W, p=(1,1), s=(1,1)))
print('SciPy Results:\n', scipy.signal.convolve2d(X, W, mode='same'))


# Subsampling layers 

# Putting everything together - Implementing a CNN

# Working with multiple input or color channels 

# ****************************************************redo

import torch 
from torchvision.io import read_image

img = read_image(r'data/test.jpg')#.permute(1,2,0).numpy()

print('Image shape:', img.shape)
print('Number of channels:', img.shape[0])
print('Image data type:', img.dtype)

# plt.imshow(img)


# Regularizing an NN with L2 regularization and dropout

import torch.nn as nn
loss_fn = nn.BCELoss()
loss = loss_fn(torch.tensor([0.9]), torch.tensor([1.0]))
l2_lambda = 0.001
conv_layer = nn.Conv2d(in_channels=3,
                       out_channels=5,
                       kernel_size=5)
l2_penalty = l2_lambda * sum([(p**2).sum() for p in conv_layer.parameters()])

loss_with_penalty = loss + l2_penalty
linear_layer = nn.Linear(10,16)
l2_penalty = l2_lambda * sum([(p**2).sum() for p in linear_layer.parameters()])
loss_with_penalty = loss + l2_penalty

# -----Loss function for classification.
#  Binary cross-entropy 

logits= torch.tensor([0.8])
probas = torch.sigmoid(logits)
target = torch.tensor([1.0])
bce_loss_fn = nn.BCELoss()
bce_logits_loss_fn = nn.BCEWithLogitsLoss()

print(f'BCE (w Probas): {bce_loss_fn(probas, target):.4f}')

print(f'BCE (w Logits): {bce_logits_loss_fn(logits, target):.4f}')

# Categorical Cross-entropy 

logits = torch.tensor([[1.5, 0.8, 2.1]])
probas = torch.softmax(logits, dim=1)
target = torch.tensor([2])
cce_loss_fn = nn.NLLLoss()
cce_logits_loss_fn = nn.CrossEntropyLoss()

print(f'CCE (w Logits): {cce_logits_loss_fn(logits, target):.4f}')
print(f'CCE (w Probas): {cce_loss_fn(torch.log(probas), target):.4f}')

# -------------------Implementing a deep CNN using PyTorch -----------------------------------
#  ---->The multilayer CNN architecture
#  
# • Input: [batchsize×28×28×1]
# • Conv_1: [batchsize×28×28×32]
# • Pooling_1: [batchsize×14×14×32]
# • Conv_2: [batchsize×14×14×64]
# • Pooling_2: [batchsize×7×7×64]
# • FC_1: [batchsize×1024]
# • FC_2 and softmax layer: [batchsize×10]

# Loading and preprocessing the data 
import torchvision
from torchvision import transforms
image_path = r'./data/'

transform = transforms.Compose([transforms.ToTensor()])

mnist_dataset = torchvision.datasets.MNIST(
    root=image_path, train=True,transform=transform, download=True)

from torch.utils.data import Subset

mnist_valid_dataset = Subset(mnist_dataset, torch.arange(10000))
mnist_train_dataset = Subset(mnist_dataset, torch.arange(10000, len(mnist_dataset)))

mnist_test_dataset = torchvision.datasets.MNIST(root=image_path, train=False, transform=transform, download=False)

from torch.utils.data import DataLoader

batch_size = 1024
torch.manual_seed(1)
train_dl = DataLoader(mnist_train_dataset, batch_size, shuffle=True, pin_memory=True)
valid_dl = DataLoader(mnist_valid_dataset, batch_size, shuffle=False, pin_memory=True)

# Implementing a CNN using the torch.nn module 

# Configuring  CNN layers in PyTorch

# Constructing a CNN in PyTorch 
model = nn.Sequential()

model.add_module('conv1', nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5, padding=2))

model.add_module('relu1', nn.ReLU())
model.add_module('pool1', nn.MaxPool2d(kernel_size=2))
model.add_module('conv2', nn.Conv2d(in_channels=32, out_channels=64,kernel_size=5, padding=2))
model.add_module('relu2', nn.ReLU())
model.add_module('pool2', nn.MaxPool2d(kernel_size=2))
x = torch.ones((4,1,28,28))
print(model(x).shape) # claculate the size of the feature map
model.add_module('flatten', nn.Flatten())
print(model(torch.ones((4,1,28,28))).shape) # claculate the size of the feature map

model.add_module('fc1', nn.Linear(3136, 1024))
model.add_module('relu3', nn.ReLU())
model.add_module('dropout', nn.Dropout(p=0.5))
model.add_module('fc2', nn.Linear(1024, 10))

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train(model, num_epochs, train_dl, valid_dl):
    print('Using device:', device )
    model.to(device)
    loss_hist_train = [0] *num_epochs
    accuracy_hist_train = [0] * num_epochs
    loss_hist_valid = [0] * num_epochs
    accuracy_hist_valid = [0] * num_epochs

    epoch_times = [0] * num_epochs

    for epoch in range(num_epochs):
        if device == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()

        model.train()
        for x_batch, y_batch in train_dl:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            pred = model(x_batch)
            loss = loss_fn(pred, y_batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            loss_hist_train[epoch] += loss.item()*y_batch.size(0) # doubt in this line

            is_correct = (
                torch.argmax(pred, dim=1) == y_batch
            ).float()

            accuracy_hist_train[epoch] += is_correct.sum().item()
        loss_hist_train[epoch] /= len(train_dl.dataset)
        accuracy_hist_train[epoch] /= len(train_dl.dataset)

        model.eval()
        with torch.no_grad():
            for x_batch, y_batch in valid_dl:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                pred = model(x_batch)
                loss = loss_fn(pred, y_batch)
                loss_hist_valid[epoch] += loss.item()*y_batch.size(0)

                is_correct = (
                    torch.argmax(pred, dim=1) == y_batch
                ).float()
                accuracy_hist_valid[epoch] += is_correct.sum().item()
        loss_hist_valid[epoch] /= len(valid_dl.dataset)
        accuracy_hist_valid[epoch] /= len(valid_dl.dataset)

        if device == 'cuda':
            torch.cuda.synchronize()
        end = time.perf_counter()
        epoch_times[epoch] = end - start

        print(f'Epoch {epoch+1} accuracy: {accuracy_hist_train[epoch]:.4f} val_accuracy: {accuracy_hist_valid[epoch]:.4f} Time: {epoch_times[epoch]:.3f}s')
    return loss_hist_train, loss_hist_valid, accuracy_hist_train, accuracy_hist_valid


torch.manual_seed(1)
num_epochs = 20

start = time.perf_counter()
hist = train(model, num_epochs, train_dl, valid_dl)
end = time.perf_counter()
print(f'Total training time {end-start}s')
        


import matplotlib.pyplot as plt 

x_arr = np.arange(len(hist[0])) + 1
fig = plt.figure(figsize=(12, 4))
ax = fig.add_subplot(1, 2, 1)
ax.plot(x_arr, hist[0], '-o', label = 'Train loss')
ax.plot(x_arr, hist[1], '--<', label='Validation loss')
ax.legend(fontsize=15)
ax = fig.add_subplot(1, 2, 2)
ax.plot(x_arr, hist[2], '-o', label='Train acc.')
ax.plot(x_arr, hist[3], '--<', label='Validation acc.')
ax.legend(fontsize=15)
ax.set_xlabel('Epoch', size=15)
ax.set_ylabel('Accuracy', size=15)
plt.show()

pred = model((mnist_test_dataset.data.unsqueeze(1)/255.).to(device))
is_correct = (torch.argmax(pred, dim=1) == mnist_test_dataset.targets.to(device)).float().cpu()
print(f'Test accuracy: {is_correct.mean():.4f}') 

model.cpu()
fig = plt.figure(figsize=(12, 4))
for i in range(12):
    ax = fig.add_subplot(2, 6, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    img = mnist_test_dataset[i][0][0,:,:]
    pred = model(img.unsqueeze(0).unsqueeze(1))
    y_pred = torch.argmax(pred)
    ax.imshow(img, cmap='gray_r')
    ax.text(0.9, 0.1, y_pred.item(),
            size=15, color='blue',
            horizontalalignment='center', verticalalignment='center', transform=ax.transAxes)
plt.show()

torch.cuda.empty_cache()

from torchinfo import summary

summary(model, input_size=(64, 1, 28, 28))  # batch 1, channels 1, 28x28

