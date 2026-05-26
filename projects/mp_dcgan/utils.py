import torch
from torch.amp import autocast 

def create_noise(batch_size, z_size, mode_z):
    if mode_z == 'uniform':
        input_z = torch.rand(batch_size, z_size, 1, 1)*2-1
    elif mode_z == 'normal':
        input_z = torch.randn(batch_size, z_size, 1, 1)
    return input_z

def d_train(x, disc_model, gen_model, d_optimizer, device, loss_fn, z_size, mode_z,scaler_d):
    d_optimizer.zero_grad()
    # Train discriminator with a real batch 
    batch_size = x.size(0)
    x = x.to(device, non_blocking=True)
    input_z = create_noise(batch_size, z_size, mode_z).to(device, non_blocking=True)

    with autocast(device_type='cuda'):
        # real batch
        d_labels_real = torch.ones(batch_size, 1, device=device)
        d_proba_real = disc_model(x)
        d_loss_real = loss_fn(d_proba_real, d_labels_real)

        # fake batch
        g_output = gen_model(input_z)
        d_proba_fake = disc_model(g_output)
        d_labels_fake = torch.zeros(batch_size, 1, device=device)
        d_loss_fake = loss_fn(d_proba_fake, d_labels_fake)
        # gradient backprop & optimize ONLY D's parameters 
        d_loss = d_loss_real + d_loss_fake
    
    # d_loss.backward()
    # d_optimizer.step()
    scaler_d.scale(d_loss).backward()
    scaler_d.step(d_optimizer)
    scaler_d.update()

    return d_loss.data.item(), d_proba_real.detach(), d_proba_fake.detach()

def g_train(x, gen_model, disc_model, loss_fn, g_optimizer, z_size, mode_z, device, scaler_g):
    g_optimizer.zero_grad()

    batch_size = x.size(0)
    input_z = create_noise(batch_size, z_size, mode_z).to(device, non_blocking=True)

    with autocast(device_type='cuda'):
        g_labels_real = torch.ones((batch_size, 1), device=device)
        g_output = gen_model(input_z)
        # print("Inside autocast:", torch.is_autocast_enabled(), "g_output dtype:", g_output.dtype)
        d_proba_fake = disc_model(g_output)
        g_loss = loss_fn(d_proba_fake, g_labels_real)
    #  gradient backprop & optimize ONLY G's parameters
    # g_loss.backward()
    # g_optimizer.step()
    scaler_g.scale(g_loss).backward()
    scaler_g.step(g_optimizer)
    scaler_g.update()

    return g_loss.data.item()


def create_samples(g_model, input_z, batch_size, image_size):
    g_output = g_model(input_z)
    images = torch.reshape(g_output, (batch_size, *image_size))
    return (images+1)/2.0