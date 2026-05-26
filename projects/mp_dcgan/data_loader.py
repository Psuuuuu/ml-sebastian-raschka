from torchvision import transforms
import torchvision
from torch.utils.data import DataLoader

# ---------------------------------Dataloader-------------------------------------------
# --------------------------------------------------------------------------------------
def get_mnist_dataloader(image_path, batch_size, **kwargs):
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
                        **kwargs)
                        # num_workers=num_workers, 
                        # pin_memory=pin_memory,
                        # prefetch_factor=prefetch_factor,
                        # persistent_workers=persistent_workers)
    return mnist_dl
# --------------------------------------------------------------------------------------