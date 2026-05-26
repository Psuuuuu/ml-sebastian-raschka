import torch 
import torch.nn as nn 
import torchvision
import numpy as np
from torchvision import transforms
image_path = r'./data'
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5), std=(0.5))
])

mnist_dataset = torchvision.datasets.MNIST(
    root=image_path, train=True,transform=transform, download= False)

from torch.utils.data import DataLoader

batch_size = 128
torch.manual_seed(1)
np.random.seed(1)

mnist_dl  = DataLoader(mnist_dataset, 
                       batch_size=batch_size, 
                       shuffle=True, 
                       drop_last=True, 
                       num_workers=0, 
                       pin_memory=True)
                    #    prefetch_factor=4)
                    #    persistent_workers=False)


# Improving the quality of synthesized iamges using a convolutional and Wasserstein GAN

# ---- Transposed convolution

# ---- Batch Normalization

# ---- Implementing the generator and discriminator 




def make_generator_network(input_size, n_filters):
    model = nn.Sequential(
        nn.ConvTranspose2d(input_size, n_filters*4, 4, 1, 0, bias=False),
        nn.BatchNorm2d(n_filters*4),
        nn.LeakyReLU(0.2),
        nn.ConvTranspose2d(n_filters*4, n_filters*2, 3, 2, 1, bias=False),
        nn.BatchNorm2d(n_filters*2),
        nn.LeakyReLU(0.2),
        nn.ConvTranspose2d(n_filters*2, n_filters, 4, 2, 1, bias=False),
        nn.BatchNorm2d(n_filters),
        nn.LeakyReLU(0.2),
        nn.ConvTranspose2d(n_filters, 1, 4, 2, 1, bias=False),
        nn.Tanh()
        )
    
    return model 

class Discriminator(nn.Module):
    def __init__(self, n_filters):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, n_filters, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Conv2d(n_filters, n_filters*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(n_filters * 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(n_filters*2, n_filters*4, 3, 2, 1, bias=False),
            nn.BatchNorm2d(n_filters*4),
            nn.LeakyReLU(0.2),
            nn.Conv2d(n_filters*4, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
            )
    
    def forward(self, input):
        output = self.network(input)
        return output.view(-1, 1).squeeze(0)


device = 'cuda' if torch.cuda.is_available() else 'cpu'

z_size = 100
image_size = (28, 28)
n_filters = 32
mode_z = 'uniform' 

gen_model = make_generator_network(z_size, n_filters).to(device)
print(gen_model)

disc_model = Discriminator(n_filters).to(device)
print(disc_model)

loss_fn = nn.BCELoss()
g_optimizer = torch.optim.Adam(gen_model.parameters(), 3e-4)
d_optimizer = torch.optim.Adam(disc_model.parameters(), 2e-4)

def create_noise(batch_size, z_size, mode_z):
    if mode_z == 'uniform':
        input_z = torch.rand(batch_size, z_size, 1, 1)*2-1
    elif mode_z == 'normal':
        input_z = torch.randn(batch_size, z_size, 1, 1)
    return input_z

def d_train(x):
    disc_model.zero_grad()
    # Train discriminator with a real batch 
    batch_size = x.size(0)
    x = x.to(device, non_blocking=True)
    d_labels_real = torch.ones(batch_size, 1, device=device)
    d_proba_real = disc_model(x)
    d_loss_real = loss_fn(d_proba_real, d_labels_real)
    # Train discriminator on a fake batch 
    input_z = create_noise(batch_size, z_size, mode_z).to(device, non_blocking=True)
    g_output = gen_model(input_z)
    d_proba_fake = disc_model(g_output)
    d_labels_fake = torch.zeros(batch_size, 1, device=device)
    d_loss_fake = loss_fn(d_proba_fake, d_labels_fake)
    # gradient backprop & optimize ONLY D's parameters 
    d_loss = d_loss_real + d_loss_fake
    d_loss.backward()
    d_optimizer.step()

    return d_loss.data.item(), d_proba_real.detach(), d_proba_fake.detach()

def g_train(x):
    gen_model.zero_grad()

    batch_size = x.size(0)
    input_z = create_noise(batch_size, z_size, mode_z).to(device, non_blocking=True)
    g_labels_real = torch.ones((batch_size, 1), device=device)

    g_output = gen_model(input_z)
    d_proba_fake = disc_model(g_output)
    g_loss = loss_fn(d_proba_fake, g_labels_real)
    #  gradient backprop & optimize ONLY G's parameters
    g_loss.backward()
    g_optimizer.step()

    return g_loss.data.item()


def create_samples(g_model, input_z):
    g_output = g_model(input_z)
    images = torch.reshape(g_output, (batch_size, *image_size))
    return (images+1)/2.0



fixed_z = create_noise(batch_size, z_size, mode_z).to(device)

epoch_samples = []
num_epochs = 100

import time
start_time = time.time()
torch.manual_seed(1)
for epoch in range(1, num_epochs+1):
    gen_model.train()
    d_losses, g_losses = [], []
    for i, (x, _) in enumerate(mnist_dl):
        d_loss, d_proba_real, d_proba_fake = d_train(x)
        d_losses.append(d_loss)
        g_losses.append(g_train(x))
    
    print(f'Epoch {epoch:03d} | Avg Losses >>',
          f'G/D {torch.tensor(g_losses).mean():.4f}',
          f'/{torch.tensor(d_losses).mean():.4f}')
    gen_model.eval()
    epoch_samples.append(
        create_samples(gen_model, fixed_z).detach().cpu().numpy()
    )
    print(f'Epoch {epoch:04d}/{num_epochs:04d} | Time elasped: {(time.time() - start_time)/60:.2f} min')
print(f'total Training Time: {(time.time() - start_time)/60:.2f} min')

import matplotlib.pyplot as plt

selected_epochs = [1, 2, 4, 10, 50, 100]
fig = plt.figure(figsize=(10,14))
for i,e in enumerate(selected_epochs):
    for j in range(5):
        ax = fig.add_subplot(6,5,i*5+j+1)
        ax.set_xticks([])
        ax.set_yticks([])
        if j == 0:
            ax.text(-0.06, 0.5, f'Epoch {e}',
                    rotation=90, size=18, color='red',
                    horizontalalignment='right',
                    verticalalignment='center',
                    transform=ax.transAxes)
        image = epoch_samples[e-1][j]
        ax.imshow(image, cmap='gray_r')