# chapter 12: Parallelizing Neural Network Training with PyTorch 
from plotting.visualize import PlotConfig
PlotConfig.enable_svg()

# PyTorch and training performance 

# Performance challenges

# What is pytorch 

# How we will learn Pytorch 

#---------------------- First steps with PyTorch 

# Installing PyTorch 

# Creating tensors in PyTorch 

import torch 
import numpy as np 

np.set_printoptions(precision=3)

a = [1, 2, 3]

b = np.array([4, 5, 6], dtype=np.int32)

t_a = torch.tensor(a)
t_b = torch.from_numpy(b)

print(t_a)
print(t_b)

t_ones = torch.ones(2,3)
print(t_ones.shape)
print(t_ones)

rand_tensor = torch.rand(2,3)
print(rand_tensor)

# Manipulating the data type and shape of a tensor 

t_a_new = t_a.to(torch.int64)
print(t_a_new.dtype)

# transposing a tensor
t = torch.rand(3,5)
t_tr = torch.transpose(t, 0, 1)
print(t.shape, ' ---> ', t_tr.shape)

# reshaping  a tensor 
t =torch.zeros(30)
t_reshape = t.reshape(5,6)
print(t_reshape.shape)

# Removing the unnecessary dimensions

t = torch.zeros(1, 2, 1, 4, 1)
t_sqz = torch.squeeze(t, 2)
print(t.shape, ' --> ', t_sqz.shape)

# ------------ Applying mathematical operations to tensors 

torch.manual_seed(1)

t1 = 2 * torch.rand(5,2) -1
t2 = torch.normal(mean=0, std=1, size=(5, 2))

# Element-wise product 
t3 = torch.multiply(t1, t2)
print(t3)

# Mean of each column in t1 
t4 = torch.mean(t1, axis=0) # type: ignore

# Matrix-matrix product (t1xt2.T)

t5 = torch.matmul(t1, torch.transpose(t2,0,1))
print(t5)

# t1.T x t2 

t6 = torch.matmul(torch.transpose(t1,0,1), t2)
print(t6)

# Norm L^p
norm_t1 = torch.linalg.norm(t1, ord=2, dim=1)
print('L^2 Norm: of t1\n',norm_t1)
print( np.sqrt(np.sum(np.square(t1.numpy()), axis=1)) )

# ----------------------- Split, stack and concatenate tensors 

# Providing the number of splits:

torch.manual_seed(1)

t = torch.rand(6)
print(t)

t_splits = torch.chunk(t, 3)
[item.numpy() for item in t_splits]

# Providing the sizes of different splits:

torch.manual_seed(1)
t = torch.rand(5)

print(t)

t_splits = torch.split(t, split_size_or_sections=[3,2])
[item.numpy() for item in t_splits]

# Cat
A = torch.ones(3)
B = torch.zeros(2)

C = torch.cat([A,B], dim=0)
print(C)

# stack 

A = torch.ones(3)
B = torch.zeros(3)
S = torch.stack([A,B], dim=1)
print(S) 
#----------------------------------------------------------
#----------------------------------------------------------
#---------------------------------------------------------- Building input pipelines in PyTroch

#  Creating a PyTorch DataLoader fro mexisting tensors 

from torch.utils.data import DataLoader, TensorDataset

t = torch.arange(6, dtype=torch.float32)

data_loader = DataLoader(t) # type: ignore # book way 
# data_loader = DataLoader(TensorDataset(t) )

for item in data_loader:
    print(item)

data_loader = DataLoader(t, batch_size=3, drop_last=False) # type: ignore
for i, batch in enumerate(data_loader, 1):
    print(f'batch {i}:', batch)

# Combining two tensors into a joint dataset 

torch.manual_seed(1)
t_x = torch.rand([4,3], dtype=torch.float32)
t_y = torch.arange(4)

from torch.utils.data import Dataset

class JoinDataset(Dataset):
    def __init__(self, x, y):
        self.x = x 
        self.y = y 
    
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

joint_dataset = JoinDataset(t_x, t_y)
for example in joint_dataset:
    print(' X: ', example[0], ' y; ', example[1])
    
from torch.utils.data import TensorDataset

joint_dataset = TensorDataset(t_x, t_y)
for example in joint_dataset:
    print(' X: ', example[0], ' y; ', example[1])


# Shuff, batch, and repeat 

torch.manual_seed(1)
data_loader = DataLoader(dataset=joint_dataset, batch_size=2, shuffle=True)
for i, batch in enumerate(data_loader, 1):
    print(f'batch {i}:', 'x:', batch[0], '\n         y:', batch[1])

for epoch in range(2):
    print(f'epoch {epoch+1}')
    for i, batch in enumerate(data_loader, 1):
        print(f'batch {i}:', 'x:', batch[0],
              '\n         y:', batch[1])


## -------------------- Creating a dataset ffrom files on your local storage disk 
from pprint import pprint
import pathlib

imgdir_path = pathlib.Path(r'data/cat_dog_images')
file_list = sorted([str(path) for path in imgdir_path.glob('*.jpg')])
pprint(file_list)

import matplotlib.pyplot as plt 
import os 
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from PIL import Image 
fig = plt.figure(figsize=(10,5))
for i, file in enumerate(file_list):
    img = Image.open(file)
    print('Image shape:', np.array(img).shape)
    ax =fig.add_subplot(2, 3, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(img)
    ax.set_title(os.path.basename(file), size=15)
plt.tight_layout()
plt.show()

labels = [1 if 'dog' in os.path.basename(file) else 0 for file in file_list]

class ImageDataset(Dataset): # type: ignore

    def __init__(self, file_list, labels):
        self.file_list = file_list
        self.labels = labels 
    
    def __getitem__(self, index):
        file = self.file_list[index]
        label = self.labels[index]
        return file, label
    
    def __len__(self):
        return len(self.labels)

image_dataset = ImageDataset(file_list, labels)

for file, label in image_dataset:
    print(file, label)

# import torchvision.transforms as transforms # old
# img_height, img_width =80, 120

# transform = transforms.Compose([ # old
#     transforms.ToTensor(),
#     transforms.Resize((img_height, img_width))
# ])

from torchvision.transforms import v2
img_height, img_width =80, 120
transform = v2.Compose([
    v2.ToImage(),
    v2.Resize((img_height, img_width)),
    v2.ToDtype(torch.uint8, scale=True),

])

class ImageDataset(Dataset):
    
    def __init__(self, file_list, labels, transform=None):
        self.file_list = file_list
        self.labels = labels 
        self.transform = transform 
    
    def __getitem__(self, index):
        img = Image.open(self.file_list[index])
        if self.transform is not None:
            img = self.transform(img)
        label = self.labels[index]
        return img, label
    
    def __len__(self):
        return len(self.labels)

image_dataset = ImageDataset(file_list, labels, transform)

fig = plt.figure(figsize=(10,6))
for i, example in enumerate(image_dataset): # type: ignore
    ax = fig.add_subplot(2,3, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(example[0].numpy().transpose((1,2,0)))
    ax.set_title(f'{example[1]}', size=15)
plt.tight_layout()
plt.show()

#------------------ Fetching available datasets from the torchvision.datasets library

#------------------------------------------------------------
# import zipfile
# from tqdm import tqdm
# import os

# zip_path = "data/celeba/img_align_celeba.zip"
# extract_path = "data/celeba/"

# # Ensure output folder exists
# os.makedirs(extract_path, exist_ok=True)

# with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#     file_list = zip_ref.infolist()
#     for file in tqdm(file_list, desc="Extracting", unit="file"):
#         zip_ref.extract(file, extract_path)

# print("Extraction complete!")
#------------------------------------------------------------


import torchvision
image_path = r'data/'
celeba_dataset = torchvision.datasets.CelebA(image_path,split='train', target_type='attr', download=False)

assert isinstance(celeba_dataset, torch.utils.data.Dataset)

celeba_dataset.__len__()

example = next(iter(celeba_dataset))

pprint(example)

pprint(celeba_dataset.attr_names)

from itertools import islice

fig = plt.figure(figsize=(12, 8))
for i, (image, attributes) in islice(enumerate(celeba_dataset), 18): # type: ignore
    ax = fig.add_subplot(3,6, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(image)
    ax.set_title(f'{attributes[31]}', size=15)
plt.show()



mnist_dataset = torchvision.datasets.MNIST(image_path, True,download=True)

assert isinstance(mnist_dataset, torch.utils.data.Dataset)

example = next(iter(mnist_dataset))
print(example)

fig = plt.figure(figsize=(15, 6))
for i, (image, label) in islice(enumerate(mnist_dataset), 10): # type: ignore
    ax = fig.add_subplot(2, 5, i+1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.imshow(image, cmap='gray_r')
    ax.set_title(f'{label}', size=15)
plt.show()


## ----------------------------- Building an NN model in PyTorch 

# The PyTorch neural network module (torch.nn)

# Building a linear regression model 

X_train = np.arange(10, dtype='float32').reshape((10,1))
y_train = np.array([1.0, 1.3, 3.1, 2.0, 5.0, 6.3, 6.6, 7.4, 8.0, 9.0], dtype='float32')

plt.plot(X_train, y_train, 'o', markersize=10)
plt.xlabel('X')
plt.ylabel('y')
plt.show()


from torch.utils.data import TensorDataset 
X_train_norm = (X_train - np.mean(X_train)) / np.std(X_train)
X_train_norm = torch.from_numpy(X_train_norm)
y_train = torch.from_numpy(y_train).float()

train_ds = TensorDataset(X_train_norm, y_train)

batch_size = 1 
train_dl = DataLoader(train_ds, batch_size, shuffle=True)

torch.manual_seed(1)
weight = torch.randn(1)
weight.requires_grad_()
bias = torch.zeros(1, requires_grad=True)

def model(xb): # xb = x batch
    return xb@ weight + bias 

def loss_fn(input, target):
    return (input-target).pow(2).mean()

learning_rate = 0.001
num_epochs = 200
log_epochs = 10

for epoch in range(num_epochs):
    for x_batch, y_batch in train_dl:
        pred = model(x_batch)
        loss = loss_fn(pred, y_batch)
        loss.backward()

        with torch.no_grad():
            weight -= weight.grad * learning_rate # type: ignore
            bias -= bias.grad * learning_rate # type: ignore
            weight.grad.zero_() # type: ignore
            bias.grad.zero_() # type: ignore

    if epoch % log_epochs == 0:
        print(f'Epoch {epoch} Loss {loss.item():.4f}')

print('Final Parameters:', weight.item(), bias.item())

X_test = np.linspace(0, 9, num=100, dtype='float32').reshape(-1,1)
X_test_norm = (X_test - np.mean(X_train)) / np.std(X_train)
X_test_norm = torch.from_numpy(X_test_norm)
y_pred = model(X_test_norm).detach().numpy()

fig = plt.figure(figsize=(13,5))
ax = fig.add_subplot(1, 2, 1)
plt.plot(X_train_norm, y_train, 'o', markersize=10)
plt.plot(X_test_norm, y_pred, '--', lw=3)
plt.legend(['Training examples', 'Linear reg.'], fontsize=15)
ax.set_xlabel('x', size=15)
ax.set_ylabel('y', size=15)
ax.tick_params(axis='both', which='major', labelsize=15)
plt.show()


##---------------- Model training via teh torch.nn and torch.optim modules 

import torch.nn as nn 

loss_fn = nn.MSELoss(reduction='mean')
input_size = 1 
output_size = 1

model = nn.Linear(input_size, output_size)
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    for x_batch, y_batch in train_dl:
        # 1 generate predictions 
        pred = model(x_batch)[:,0]
        # 2. Calculate loss 
        loss = loss_fn(pred, y_batch)
        # 3. Compute gradients 
        loss.backward()
        # 4. Update parameters using gradients 
        optimizer.step()
        # 5. Reset the gradients to zero
        optimizer.zero_grad()
    if epoch % log_epochs ==0:
        print(f'Epoch {epoch} Loss {loss.item():.4f}')

print('Final Parameters:', model.weight.item(), model.bias.item())


X_test = np.linspace(0, 9, num=100, dtype='float32').reshape(-1,1)
X_test_norm = (X_test - np.mean(X_train)) / np.std(X_train)
X_test_norm = torch.from_numpy(X_test_norm)
y_pred = model(X_test_norm).detach().numpy()

fig = plt.figure(figsize=(13,5))
ax = fig.add_subplot(1, 2, 1)
plt.plot(X_train_norm, y_train, 'o', markersize=10)
plt.plot(X_test_norm, y_pred, '--', lw=3)
plt.legend(['Training examples', 'Linear reg.'], fontsize=15)
ax.set_xlabel('x', size=15)
ax.set_ylabel('y', size=15)
ax.tick_params(axis='both', which='major', labelsize=15)
plt.show()

## -------------- Building a multilayer perceptron for classifying flowers in the Iris dataset

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()

X = iris['data']
y =  iris['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1./3, random_state=1)

X_train_norm = (X_train - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
# X_train_norm = (X_train - np.mean(X_train)) / np.std(X_train)

# X_train_norm_withaxis = (X_train - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
# X_train_norm_noaxis = (X_train - np.mean(X_train)) / np.std(X_train)
# print(X_train_norm_withaxis[:,0].mean(), X_train_norm_withaxis[:,1].mean(), X_train_norm_withaxis[:,2].mean())
# print(X_train_norm_noaxis[:,0].mean(), X_train_norm_noaxis[:,1].mean(), X_train_norm_noaxis[:,2].mean())

X_train_norm = torch.from_numpy(X_train_norm).float()
y_train = torch.from_numpy(y_train)

train_ds = TensorDataset(X_train_norm, y_train)
torch.manual_seed(1)
batch_size = 2

train_dl = DataLoader(train_ds,batch_size, shuffle=True)

class Model(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        x = self.layer1(x)
        x = nn.Sigmoid()(x) # sigmoid = nn.Sigmoid(); x = sigmoid(x)
        x = self.layer2(x)
        # x = nn.Softmax(dim=1)(x)
        return x 

input_size = X_train_norm.shape[1]
hidden_size = 16
output_size = 3

model = Model(input_size, hidden_size, output_size)

learning_rate = 0.001
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

num_epochs = 100
loss_hist = [0] * num_epochs
accuracy_hist = [0] * num_epochs
for epoch in range(num_epochs):
    for x_batch, y_batch in train_dl:
        pred = model(x_batch)
        loss = loss_fn(pred, y_batch)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        loss_hist[epoch] += loss.item()*y_batch.size(0)
        is_correct = (torch.argmax(pred,dim=1) == y_batch).float()
        accuracy_hist[epoch] += is_correct.sum()
    loss_hist[epoch] /= len(train_dl.dataset)
    accuracy_hist[epoch] /= len(train_dl.dataset)

fig = plt.figure(figsize=(12, 5))
ax = fig.add_subplot(1, 2, 1)
ax.plot(loss_hist, lw =3)
ax.set_title('Training loss', size=15)
ax.set_xlabel('Epoch', size=15)
ax.tick_params(axis='both', which='major', labelsize=15)
ax = fig.add_subplot(1,2, 2)
ax.plot(accuracy_hist, lw=3)
ax.set_title('Training accuracy', size=15)
ax.set_xlabel('Epoch', size=15)
ax.tick_params(axis='both', which='major', labelsize=15)
plt.show()

# ------------- Evaluating the trained model on the test dataset 

X_test_norm = (X_test - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
X_test_norm = torch.from_numpy(X_test_norm).float()
y_test = torch.from_numpy(y_test)
pred_test = model(X_test_norm)
correct = (torch.argmax(pred_test, dim=1) == y_test).float()
accuracy = correct.mean()

print(f'Test Acc.: {accuracy:.4f}')

## ------ Saving and reloading the trained model 

path = r'models/NN/iris_classifier.pt'
torch.save(model, path)

model_new = torch.load(path, weights_only=False)
model_new.eval()

pred_test = model_new(X_test_norm)
correct = (torch.argmax(pred_test, dim=1) == y_test).float()
accuracy = correct.mean()
print(f'Test Acc.: {accuracy:.4f}')

path = r'models/NN/iris_classifier_state.pt'
torch.save(model.state_dict(), path)

model_new = Model(input_size, hidden_size, output_size)
model_new.load_state_dict(torch.load(path))

## ---------------- Choosing activation functions for multilayer neural networks 

## ----- Logistic fucntion recap 

import numpy as np 
X = np.array([1, 1.4, 2.5]) ## first value must be 1
w = np.array([0.4, 0.3, 0.5])

def net_input(X, w):
    return np.dot(X, w)
def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))
def logitstic_activation(X, w):
    z = net_input(X, w)
    return logistic(z)
print(f'P(y=1|x) = {logitstic_activation(X, w):.3f}')


# plt.plot(np.arange(-10,10,1), logistic(np.arange(-10,10,1)))
# plt.plot()

# W : array with shape = (n_output_units, n_hidden_uints +1)
#     note that the first column are the bias units
W = np.array([ [1.1, 1.2, 0.8, 0.4],
                                    [0.2, 0.4, 1.0, 0.2],
                                    [0.6, 1.5, 1.2, 0.7]])

# A : data array with shape = (n_hidden_units + 1, n_samples)
#     Note that the first column of this array must be 1
A = np.array([[1, 0.1, 0.4, 0.6]])
Z = np.dot(W, A[0])
y_probas = logistic(Z)
print('Net Input: \n', Z)
print('Output Units:\n', y_probas)

y_class = np.argmax(Z, axis=0)
print('Predicted class label:', y_class)

## -------- Estimating class probabilities in multiclass classification via the softmax function 

def softmax(z):
    return np.exp(z) / np.sum(np.exp(z))
y_probas = softmax(Z)
print('Probabilities:\n', y_probas)
np.sum(y_probas)



torch.softmax(torch.from_numpy(Z), dim=0)

# ---------- Broadening the output spectrum using a hyperbolic tangent 

def tanh(z):
    e_p = np.exp(z)
    e_m = np.exp(-z)
    return (e_p - e_m) / (e_p + e_m)

z = np.arange(-5,5, 0.005)
log_act = logistic(z)
tanh_act = tanh(z)
plt.ylim([-1.5, 1.5])
plt.xlabel('net input $z$')
plt.ylabel('activation $\phi(z)$')
plt.axhline(1, color='black', linestyle=':')
plt.axhline(0.5, color='black', linestyle=':')
plt.axhline(0, color='black', linestyle=':')
plt.axhline(-0.5, color='black', linestyle=':')
plt.axhline(-1, color='black', linestyle=':')
plt.plot(z, tanh_act, linewidth=3, linestyle='--', label='tanh')
plt.plot(z, log_act, linewidth=3, label='logistic')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

print(z)
print(np.tanh(z))
print(torch.tanh(torch.from_numpy(z)))

# logistic function 
from scipy.special import expit # exponential inverse of logit
expit(z)
torch.sigmoid(torch.from_numpy(z))

# ------- Rectified linear unit activation 

torch.relu(torch.from_numpy(z))

