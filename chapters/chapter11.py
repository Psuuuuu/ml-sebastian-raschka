# Chapter 11: Implementing a Multilayer Artificial Neural Network fom Scratch 
import matplotlib.pyplot as plt
from plotting.visualize import PlotConfig
PlotConfig.enable_svg()
import numpy as np 
import pandas as pd 
#---- Modeling complex functions with artifical neural networks 

# Single-layer neural network recap 

# Introducing the multilayer neural netowrks architecture 

# activating a neural netowrk via forward propagation

# --------Classifying handwritten digits 

# Obtaining and preparing the MNIST dataset 

from sklearn.datasets import fetch_openml

X, y = fetch_openml('mnist_784', version =1, return_X_y=True)


X = X.to_numpy()
y = y.astype(int).to_numpy() # type: ignore 


print(X.shape, y.shape)

# normalize the pixels values to the range -1 to 1 (originally 0 to 255)

X = ((X/225.) - .5) * 2

fig, ax = plt.subplots(nrows=2, ncols=5, sharex=True, sharey=True)

ax = ax.flatten()
for i in range(10):
    img = X[y==i][0].reshape(28,28)
    ax[i].imshow(img, cmap='Greys')
ax[0].set_xticks([])
ax[0].set_yticks([])
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(nrows=5,
                       ncols=5,
                       sharex=True,
                       sharey=True)
ax = ax.flatten()
for i in range(25):
    img = X[y==7][i].reshape(28,28)
    ax[i].imshow(img,cmap='Greys')
ax[0].set_xticks([])
ax[0].set_yticks([])
plt.tight_layout()
plt.show()

from sklearn.model_selection import train_test_split

X_temp, X_test, y_temp, y_test = train_test_split(X,y, test_size=10000, random_state=123, stratify=y)

X_train, X_valid, y_train, y_valid = train_test_split(X_temp, y_temp, test_size=5000, random_state=123, stratify=y_temp)

#--- Implementing a multilayer perceptron 

from models.NN.neuralnetMLP import NeuralNetMLP, int_to_onehot, sigmoid

model = NeuralNetMLP(num_features=28*28,num_hidden=50, num_classes=10)

##  coding the neural netowrk training loop 

num_epochs = 50
minibatch_size = 100

def minibatch_generator(X, y, minibatch_size):
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    for start_idx in range(0, indices.shape[0] - minibatch_size + 1, minibatch_size):
        batch_idx = indices[start_idx: start_idx + minibatch_size]
        yield X[batch_idx], y[batch_idx]

# iterate over training epochs 
for i in range(num_epochs):
    # iterate over minibatches 
    minibatch_gen = minibatch_generator(X_train, y_train, minibatch_size)
    for X_train_mini, y_train_mini in minibatch_gen:
        # print(X_train_mini.shape)
        # print(y_train_mini.shape)
        break
    break 

print(X_train_mini.shape)
print(y_train_mini.shape)

def mse_loss(targets, probas, num_labels=10):
    onehot_targets = int_to_onehot(targets, num_labels=num_labels)
    return np.mean((onehot_targets - probas)**2)

def accuracy(targets, predicted_labels):
    return np.mean(predicted_labels == targets)

_, probas = model.forward(X_valid)
mse = mse_loss(y_valid, probas)
print(f'Initial validation MSE: {mse:.1f}')

predicted_labels = np.argmax(probas, axis=1)
acc = accuracy(y_valid, predicted_labels)
print(f'Initial validation accuracy: {acc*100:.1f}%')


def compute_mse_and_acc(nnet, X, y, num_labels=10, minibatch_size = 100):

    mse, correct_pred, num_examples = 0., 0, 0
    minibatch_gen = minibatch_generator(X, y, minibatch_size)
    for i, (features, targets) in enumerate(minibatch_gen):
        _, probas = nnet.forward(features)
        predicted_labels = np.argmax(probas, axis=1)
        onehot_targets = int_to_onehot(targets, num_labels=num_labels)
        loss = np.mean((onehot_targets - probas)**2)
        correct_pred += (predicted_labels == targets).sum()
        num_examples += targets.shape[0]
        mse += loss
    mse = mse/i 
    acc = correct_pred/num_examples
    return mse, acc 

mse, acc = compute_mse_and_acc(model, X_valid, y_valid)
print(f'Initial valid MSE: {mse:.1f}',
      f'\nInitial valid acuracy: {acc*100:.1f}%')


def train(model: NeuralNetMLP, X_train, y_train, X_valid, y_valid, num_epochs, learning_rate=0.1):
    epoch_loss = []
    epoch_train_acc = []
    epcoh_valid_acc = []

    for e in range(num_epochs):
        # iterate over minibatches 
        minibatch_gen = minibatch_generator(X_train, y_train, minibatch_size)
        for X_train_mini, y_train_mini in minibatch_gen:
            # compute outputs 
            a_h, a_out = model.forward(X_train_mini)

            # compute gradients
            d_loss__d_w_out, d_loss__d_b_out, \
            d_loss__d_w_h, d_loss__d_b_h = model.backward(X_train_mini, a_h, a_out, y_train_mini)

            # update weights 
            model.weight_h -= learning_rate * d_loss__d_w_h 
            model.bias_h -= learning_rate * d_loss__d_b_h 
            model.weight_out -= learning_rate * d_loss__d_w_out
            model.bias_out -= learning_rate * d_loss__d_b_out

        # epoch logging 
        train_mse, train_acc = compute_mse_and_acc(model, X_train, y_train)
        valid_mse, valid_acc = compute_mse_and_acc(model, X_valid, y_valid)

        train_acc, valid_acc = train_acc*100, valid_acc*100
        epoch_train_acc.append(train_acc)
        epcoh_valid_acc.append(valid_acc)
        epoch_loss.append(train_mse)
        print(f'Epoch: {e+1:03d}/{num_epochs:03d}',
              f'| Train MSE: {train_mse:.2f} ',
              f'| Train Acc: {train_acc:2f}%',
              f'| Valid Acc: {valid_acc:.2f}%')
    return epoch_loss, epoch_train_acc, epcoh_valid_acc


np.random.seed(123) # for the training set shuffling 
epoch_loss, epoch_train_acc, epoch_valid_acc = train(model, 
                                                     X_train, 
                                                     y_train, 
                                                     X_valid, 
                                                     y_valid,
                                                     num_epochs=50, 
                                                     learning_rate=0.1)

##------ Evaluating the neural network performance 
plt.plot(range(len(epoch_loss)), epoch_loss)
plt.ylabel('Mean squared error')
plt.xlabel('Epoch')
plt.show()

plt.plot(range(len(epoch_train_acc)), epoch_train_acc, label='Training')
plt.plot(range(len(epoch_valid_acc)), epoch_valid_acc, label='Validation')
plt.ylabel('Accuracy')
plt.xlabel('Epochs')
plt.legend(loc='lower right')
plt.show()

test_mse, test_acc = compute_mse_and_acc(model, X_test, y_test)
print(f'Test accuracy: {test_acc*100:.2f}%')

X_test_subset = X_test[:1000, :]
y_test_subset = y_test[:1000]
_, probas = model.forward(X_test_subset)
test_pred = np.argmax(probas, axis=1)
misclassified_images = X_test_subset[y_test_subset != test_pred][:25]
misclassified_labels = test_pred[y_test_subset != test_pred][:25]
correct_labels = y_test_subset[y_test_subset != test_pred][:25]

fig, ax = plt.subplots(nrows=5, ncols=5,
                       sharex=True, sharey=True,
                       figsize=(8,8))
ax = ax.flatten()

for i in range(25):
    img = misclassified_images[i].reshape(28,28)
    ax[i].imshow(img, cmap='Greys', interpolation='nearest')
    ax[i].set_title(f'{i+1}) '+
                    f'True: {correct_labels[i]}\n'+
                    f'Predicted: {misclassified_labels[i]}')
ax[0].set_xticks([])
ax[0].set_yticks([])
plt.tight_layout()
plt.show()

## distribution of missclassified images self 
_, probas = model.forward(X_test)
test_pred = np.argmax(probas, axis=1)
missclassfied_X_test = X_test[y_test != test_pred]
no_classes = np.zeros(shape=np.unique(y_test).shape[0])
for i in np.unique(y_test):
    count_ = (y_test[y_test != test_pred] == i).sum()
    no_classes[i] = count_

#---
mis_idx = (y_test != test_pred)
mis_labels = y_test[mis_idx]
# unique counts 
classes, counts = np.unique(mis_labels, return_counts=True)

for c, cnt in zip(classes, counts):
    print(f"Class {c}: {cnt} misclassified samples")

from sklearn.metrics import confusion_matrix

conf_matrix = confusion_matrix(y_test, test_pred)
print(conf_matrix)

from sklearn.metrics import ConfusionMatrixDisplay

disp = ConfusionMatrixDisplay(conf_matrix)
disp.plot(cmap='Blues')

misclassified_counts = conf_matrix.sum(axis=1) - np.diag(conf_matrix)
print(misclassified_counts)

# from sklearn.metrics import ConfusionMatrixDisplay

# disp = ConfusionMatrixDisplay(conf_matrix)
# disp.plot(cmap='Blues')
# plt.gca().invert_yaxis()  # flips y-axis so 0 is at the bottom
# plt.show()

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Make a copy so we don't modify the actual confusion matrix
conf_matrix_offdiag = conf_matrix.copy()
np.fill_diagonal(conf_matrix_offdiag, 0)  # set diagonal to 0

disp = ConfusionMatrixDisplay(conf_matrix_offdiag)
disp.plot(cmap='Reds')  # choose a colormap
plt.title("Confusion Matrix (off-diagonal only)")
plt.show()

#---- Training an artificial neural network 

# Computing the loss function

# Developing your understanding of backpropagation

# Training neural networks via backpropagation 

#  About convergence in neural networks 

# A few last words about the neural netowrk implementation  

