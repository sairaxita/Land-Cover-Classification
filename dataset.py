import torch
from torchvision.transforms import transforms
from typing import Union, List, Tuple
import config
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

def get_image(path: str) -> torch.Tensor:
    img = Image.open(path)
    
    # Convert to RGB if the image has transparency (RGBA) or other formats
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # img.show()
    transform = transforms.Compose([
                                    transforms.Resize(size=(224, 224)),
                                    # transforms.CenterCrop(224),
                                    transforms.ToTensor(),
                                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                                    ])
    
    # transforms.ToTensor() converts PIL Image to torch.Tensor
    img_tensor = transform(img)
    assert isinstance(img_tensor, torch.Tensor), "Transform should return a tensor"
    return img_tensor


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

def to_device(data: Union[torch.Tensor, List, Tuple], device: torch.device) -> Union[torch.Tensor, List]:
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)

class DeviceDataLoader():
    def __init__(self, dl, device):
        self.dl = dl
        self.device = device
        
    def __iter__(self):
        for b in self.dl:
            yield to_device(b, self.device)
            
    def __len__(self):
        return len(self.dl)
    