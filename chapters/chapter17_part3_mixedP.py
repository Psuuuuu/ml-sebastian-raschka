import torch 
import torch.nn as nn 
from torch.autograd import grad as torch_grad
import time
from torchvision import transforms
import torchvision
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torch.amp import autocast, GradScaler
import numpy as np
import gc  

import os 
import datetime
import yaml 


def create_experiment_folder(config, batch_size, epochs, gen_model, disc_model, base="chapter_17_part3"):
    os.makedirs(base, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder_name = f"{timestamp}-b{batch_size}-e{epochs}"
    folder_path = os.path.join(base, folder_name)

    os.makedirs(folder_path, exist_ok=True)

    torch.save({
        "generator_state": gen_model.state_dict(),
        "discriminator_state": disc_model.state_dict()
        }, 
        os.path.join(folder_path, "checkpoint.pt"))

    with open(os.path.join(folder_path, "config.yaml"), "w") as f:
        yaml.dump(config, f)
        
    return folder_path

def plot_training_results(g_losses, d_losses, epoch_samples_wgan, exp_folder, num_epochs):
    fig = plt.figure(figsize =(16,9))

    gs = fig.add_gridspec(1,2)

    ax_loss = fig.add_subplot(gs[0,0])
    num_rows = 6
    gs_img = gs[0,1].subgridspec(num_rows,5)


    ax_loss.plot(g_losses, label='Generator loss')
    ax_loss.plot(d_losses, label='Discriminator loss')
    ax_loss.legend(fontsize=20)
    ax_loss.set_xlabel('Iteration', size=15)
    ax_loss.set_ylabel('Loss', size=15)
    ax_loss.set_title('Losses')



    selected_epochs = np.linspace(1, num_epochs, num_rows, dtype=int)
    for i,e in enumerate(selected_epochs):
        for j in range(5):
            ax = fig.add_subplot(gs_img[i,j])
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.text(-0.06, 0.5, f'Epoch {e}',
                        rotation=90, size=18, color='red',
                        horizontalalignment='right',
                        verticalalignment='center',
                        transform=ax.transAxes)
            image = epoch_samples_wgan[e-1][j]
            ax.imshow(image, cmap='gray_r')

    plt.tight_layout()
    plt.savefig(os.path.join(exp_folder, "results.svg"), format="svg")
    plt.show()
    plt.close(fig)

def print_memory_stats(label="MEMORY INFO"):     # >>> ADDED
    print(f"\n----- {label} -----")

    if torch.cuda.is_available():
        mem_alloc = torch.cuda.memory_allocated() / (1024**2)
        mem_res   = torch.cuda.memory_reserved()  / (1024**2)
        mem_total = torch.cuda.get_device_properties(0).total_memory / (1024**2)

        print(f"GPU Memory Allocated : {mem_alloc:.2f} MB")
        print(f"GPU Memory Reserved  : {mem_res:.2f} MB")
        print(f"GPU Total Memory     : {mem_total:.2f} MB")
        print(f"GPU Free (est.)      : {mem_total - mem_res:.2f} MB")
    else:
        print("No CUDA GPU available.")
    print("---------------------------\n")

# ---------------------------------Dataloader-------------------------------------------
# --------------------------------------------------------------------------------------
def get_mnist_dataloader(image_path, batch_size, num_workers, pin_memory, prefetch_factor, persistent_workers):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5), std=(0.5))
    ])

    mnist_dataset = torchvision.datasets.MNIST(
        root=image_path, train=True,transform=transform, download= False)

    mnist_dl  = DataLoader(mnist_dataset, 
                        batch_size=batch_size, 
                        shuffle=True, 
                        drop_last=True, 
                        num_workers=num_workers, 
                        pin_memory=pin_memory,
                        prefetch_factor=prefetch_factor,
                        persistent_workers=persistent_workers)
    return mnist_dl
# --------------------------------------------------------------------------------------

# -------------------- Dissimilarity measures between two distributions 

# Using EM distance in practice for GANs

# Gradient penalty

# -------------- Implementing WGAN-GP to train the DCGAN model 

def make_generator_network_wgan(input_size, n_filters):
    model = nn.Sequential(
        nn.ConvTranspose2d(input_size, n_filters*4, 4, 1, 0, bias=False),
        nn.InstanceNorm2d(n_filters*4),
        nn.LeakyReLU(0.2),

        nn.ConvTranspose2d(n_filters*4, n_filters*2, 3, 2, 1, bias=False),
        nn.InstanceNorm2d(n_filters*2),
        nn.LeakyReLU(0.2),

        nn.ConvTranspose2d(n_filters*2, n_filters, 4, 2, 1, bias=False),
        nn.InstanceNorm2d(n_filters),
        nn.LeakyReLU(0.2),

        nn.ConvTranspose2d(n_filters, 1, 4, 2, 1, bias=False),

        nn.Tanh()
    )

    return model

class DiscriminatorWGAN(nn.Module):
    def __init__(self, n_filters):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, n_filters, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2),

            nn.Conv2d(n_filters, n_filters*2, 4, 2, 1, bias=True),
            nn.InstanceNorm2d(n_filters*2),
            nn.LeakyReLU(0.2),

            nn.Conv2d(n_filters*2, n_filters*4, 3, 2, 1, bias=False),
            nn.InstanceNorm2d(n_filters*4),
            nn.LeakyReLU(0.2),

            nn.Conv2d(n_filters*4, 1, 4, 1, 0, bias=True),
            # nn.Sigmoid()
        )
    
    def forward(self, input):
        output = self.network(input)
        return output.view(-1, 1) #.squeeze(0)

def gradient_penalty(real_data, generated_data, disc_model, lambda_gp, device):
    batch_size = real_data.size(0)

    # Calculate interpolation
    alpha = torch.rand(real_data.shape[0], 1, 1, 1, requires_grad=True, device=device)
    interpolated = alpha * real_data + (1 - alpha) * generated_data
    interpolated.requires_grad_(True) # added by me


    # Calculate probabitlity of interpolated examples 
    proba_interpolated = disc_model(interpolated)

    # Calcualte gradients of probabilities 
    gradients = torch_grad(
        outputs=proba_interpolated, inputs=interpolated, grad_outputs=torch.ones(proba_interpolated.size(), device=device), create_graph=True, retain_graph=True
    )[0]

    gradients = gradients.view(batch_size, -1)
    gradients_norm = gradients.norm(2, dim=1)
    return lambda_gp * ((gradients_norm - 1)**2).mean()

def create_noise(batch_size, z_size, mode_z):
    if mode_z == 'uniform':
        input_z = torch.rand(batch_size, z_size, 1, 1)*2-1
    elif mode_z == 'normal':
        input_z = torch.randn(batch_size, z_size, 1, 1)
    return input_z

def d_train_wgan(x, disc_model, gen_model, z_size, mode_z, d_optimizer, lambda_gp, device, scaler_d):
    d_optimizer.zero_grad()

    batch_size = x.size(0)
    x = x.to(device)

    # Calculate probabilities on real and generated data
    input_z = create_noise(batch_size, z_size, mode_z).to(device)

    with autocast(device_type='cuda'):
        d_real = disc_model(x)
        g_output = gen_model(input_z)
        d_generated = disc_model(g_output)
    gp = gradient_penalty(x.detach(), g_output.detach(), disc_model, lambda_gp, device)
        # d_loss = d_generated.mean() - d_real.mean() + gradient_penalty(x.detach(), g_output.detach(), disc_model, lambda_gp, device)
    with autocast(device_type='cuda'):
        d_loss = d_generated.mean() - d_real.mean()
    d_loss = d_loss + gp
    
    scaler_d.scale(d_loss).backward()
    scaler_d.step(d_optimizer)
    scaler_d.update()

    # d_loss.backward()
    # d_optimizer.step()
    return d_loss.detach().item()

def g_train_wgan(x, gen_model, disc_model, z_size, mode_z, g_optimizer, device, scaler_g):
    g_optimizer.zero_grad()

    batch_size = x.size(0)
    input_z = create_noise(batch_size, z_size, mode_z).to(device)

    with autocast('cuda'):
        g_output = gen_model(input_z)
        d_generated = disc_model(g_output)
        g_loss = -d_generated.mean()

    # gradient backprop and optimize ONLY G's parameters 
    scaler_g.scale(g_loss).backward()
    scaler_g.step(g_optimizer)
    scaler_g.update()

    # g_loss.backward()
    # g_optimizer.step()
    return g_loss.detach().item()

def create_samples(g_model, input_z, batch_size, image_size):
    g_output = g_model(input_z)
    images = torch.reshape(g_output, (batch_size, *image_size))
    return (images+1)/2.0


# ------------ Data loader------------
image_path = r'./data'
image_size = (28, 28)
batch_size = 32
num_workers= 2
pin_memory = True
prefetch_factor = 10
persistent_workers = True
# ------------------------------------


# -------------------Model parameters----------------
epoch_samples_wgan = []
lambda_gp = 10.0
num_epochs = 5
torch.manual_seed(1)
critic_iterations = 5
z_size = 100
n_filters = 32
mode_z = 'uniform' 
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# ---------------------------------------------------

if __name__ == '__main__':
    print('----------------->Mixed precision Training<-----------------')
    # ----------------- MEMORY CLEAN START -----------------
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    # -------------------------------------------------------
    print_memory_stats("BEFORE TRAINING")      # >>> ADDED
    config = {
        "image_path": image_path,
        "image_size": image_size,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "prefetch_factor": prefetch_factor,
        "persistent_workers": persistent_workers,
        "lambda_gp": lambda_gp,
        "num_epochs": num_epochs,
        "critic_iterations": critic_iterations,
        "z_size": z_size,
        "n_filters": n_filters,
        "mode_z": mode_z,
    }

    print('Training started')
    mnist_dl = get_mnist_dataloader(image_path, batch_size, num_workers, pin_memory, prefetch_factor, persistent_workers)
    fixed_z = create_noise(batch_size, z_size, mode_z).to(device)
    gen_model = make_generator_network_wgan(z_size, n_filters=n_filters).to(device)
    disc_model = DiscriminatorWGAN(n_filters).to(device)
    g_optimizer = torch.optim.Adam(gen_model.parameters(), 2e-4)
    d_optimizer = torch.optim.Adam(disc_model.parameters(), 2e-4)

    scaler_g = GradScaler(enabled=(device=='cuda'))
    scaler_d = GradScaler(enabled=(device=='cuda'))

    print(f"GradScaler G enabled: {scaler_g.is_enabled()}")
    print(f"GradScaler D enabled: {scaler_d.is_enabled()}")

    start_time = time.time()
    for epoch in range(1, num_epochs+1):
        gen_model.train()
        d_losses, g_losses = [], []
        for i, (x, _) in enumerate(mnist_dl):
            for _ in range(critic_iterations):
                d_loss = d_train_wgan(x, 
                                      disc_model, 
                                      gen_model, 
                                      z_size, 
                                      mode_z, 
                                      d_optimizer, 
                                      lambda_gp, 
                                      device,
                                      scaler_d)
            d_losses.append(d_loss)
            g_losses.append(g_train_wgan(x, 
                                         gen_model, 
                                         disc_model, 
                                         z_size, 
                                         mode_z, 
                                         g_optimizer, 
                                         device,
                                         scaler_g))
        
        print(f'Epoch {epoch:03d} | D Loss >> {torch.tensor(d_losses).mean():+.4f} | Time elasped: {(time.time() - start_time)/60:.2f} min')
        gen_model.eval()
        epoch_samples_wgan.append( create_samples(gen_model, fixed_z, batch_size, image_size).detach().cpu().numpy() )

    print_memory_stats("AFTER Training")       # >>> ADDED
    print('----------------Saving  results-----------------')
    exp_folder = create_experiment_folder(config, batch_size, num_epochs, gen_model, disc_model, base= "chapter_17_part3_MP")
    plot_training_results(g_losses, d_losses, epoch_samples_wgan, exp_folder, num_epochs=num_epochs)

    # ----------------- MEMORY CLEAN END ---------------------

    print('----------------Cleaning memory-----------------')
    del gen_model, disc_model, g_optimizer, d_optimizer, mnist_dl, fixed_z
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    # --------------------------------------------------------
    print('----------------------END-----------------------')