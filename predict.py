from dataset import to_device, get_device, get_image
from model import get_model
import torch
import config
from typing import Union


def predict_single() -> str:
    image = get_image(config.PATH)  # Returns torch.Tensor after transforms
    device = get_device()
    model = get_model()
    model.eval()
    xb = image.unsqueeze(0)  # Add batch dimension
    xb = to_device(xb, device)
    preds = model(xb)
    _, prediction = torch.max(preds.cpu().detach(), dim=1)
    result = decode_target(int(prediction), text_labels=True)
    return str(result)  # Ensure we always return a string


def decode_target(target: int, text_labels: bool = True) -> Union[str, int]:
    if text_labels:
        return config.IDX_CLASS_LABELS[target]
    else:
        return target
    