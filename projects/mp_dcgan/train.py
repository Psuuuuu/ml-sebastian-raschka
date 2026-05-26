import yaml
from pathlib import Path
import torch 
import numpy as np
import torch.nn as nn
import time
import matplotlib.pyplot as plt
from model import make_generator_network, Discriminator
from utils import create_noise, g_train, d_train, create_samples
from data_loader import get_mnist_dataloader

from torch.amp import autocast, GradScaler





CONFIG_PATH = Path(__file__).parent / "config.yaml"

with open(CONFIG_PATH, 'r') as f:
    config = yaml.safe_load(f)

paths = config["paths"]
training = config["training"]
image_cfg = config["image"]
system = config["system"]
visualization = config["visualization"]
dataloader_cfg = config["dataloader"]

# print(type(config["training"]["learning_rate_g"]), config["training"]["learning_rate_g"])

# ------------------------------------
# ------------------------------------
# ------------------------------------
if system["device"] == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(system["device"])

batch_size = training["batch_size"]
torch.manual_seed(system["seed"])
np.random.seed(system["seed"])
image_path = paths["data"]
z_size = training["z_size"]
image_size = tuple(image_cfg["size"])
n_filters = training["n_filters"]
mode_z = training["mode_z"]
num_epochs = training["num_epochs"]
use_mixed_precision = system.get("use_mixed_precision", True)
# print("use_mixed_precision:", use_mixed_precision, type(use_mixed_precision))
# ------------------------------------
# ------------------------------------
# ------------------------------------



# batch_size = 128
# torch.manual_seed(1)
# np.random.seed(1)
# image_path = r'../../chapters/data'
# z_size = 100
# image_size = (28, 28)
# n_filters = 32
# mode_z = 'uniform' 
# num_epochs = 1



if __name__ == "__main__":


    mnist_dl = get_mnist_dataloader(image_path, batch_size, **dataloader_cfg)
    gen_model = make_generator_network(z_size, n_filters).to(device)
    disc_model = Discriminator(n_filters).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    g_optimizer = torch.optim.Adam(gen_model.parameters(), training["learning_rate_g"])
    d_optimizer = torch.optim.Adam(disc_model.parameters(), training["learning_rate_d"])
    fixed_z = create_noise(batch_size, z_size, mode_z).to(device)

    scaler_g = GradScaler(device, enabled=use_mixed_precision)
    scaler_d = GradScaler(device, enabled=use_mixed_precision)

    # print("AMP enabled:", torch.is_autocast_enabled())
    print(f"Mixed precision enabled: {use_mixed_precision}")
    print(f"GradScaler G enabled: {scaler_g.is_enabled()}")
    print(f"GradScaler D enabled: {scaler_d.is_enabled()}")

    epoch_samples = []

    start_time = time.time()
    for epoch in range(1, num_epochs+1):
        gen_model.train()
        d_losses, g_losses = [], []
        for i, (x, _) in enumerate(mnist_dl):
            d_loss, d_proba_real, d_proba_fake = d_train(x,
                                                         disc_model, 
                                                         gen_model, 
                                                         d_optimizer, 
                                                         device, 
                                                         loss_fn, 
                                                         z_size, 
                                                         mode_z,
                                                         scaler_d)
            d_losses.append(d_loss)
            g_losses.append(g_train(x, 
                                    gen_model, 
                                    disc_model, 
                                    loss_fn, g_optimizer, 
                                    z_size, 
                                    mode_z, device,
                                    scaler_g))
        
        print(f'Epoch {epoch:03d} | Avg Losses >>',
            f'G/D {torch.tensor(g_losses).mean():.4f}',
            f'/{torch.tensor(d_losses).mean():.4f}')
        gen_model.eval()
        epoch_samples.append(
            create_samples(gen_model, fixed_z, batch_size, image_size).detach().cpu().numpy()
        )
        print(f'Epoch {epoch:04d}/{num_epochs:04d} | Time elasped: {(time.time() - start_time)/60:.2f} min')
    print(f'total Training Time: {(time.time() - start_time)/60:.2f} min')



    selected_epochs = visualization["selected_epochs"]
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
    plt.tight_layout()
    plt.show()

# mixed pre
# Epoch 0299/0300 | Time elasped: 11.24 min
# Epoch 300 | Avg Losses >> G/D 2.5773 /0.3304
# Epoch 0300/0300 | Time elasped: 11.28 min
# total Training Time: 11.28 min

# normal
# Epoch 0299/0300 | Time elasped: 11.01 min
# Epoch 300 | Avg Losses >> G/D 2.6811 /0.3253
# Epoch 0300/0300 | Time elasped: 11.05 min
# total Training Time: 11.05 min