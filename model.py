import torch.nn as nn
import torchvision.models as models
import torch
import config
import os


class LULC_Model(nn.Module):
    def __init__(self):
        super().__init__()
        # Fix deprecation warning by using weights parameter instead of pretrained
        try:
            from torchvision.models import Wide_ResNet50_2_Weights
            self.network = models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        except ImportError:
            # Fallback for older torchvision versions
            self.network = models.wide_resnet50_2(pretrained=True)
        
        n_inputs = self.network.fc.in_features
        self.network.fc = nn.Sequential(  # type: ignore
                              nn.Linear(n_inputs, 256),
                              nn.ReLU(),
                              nn.Dropout(0.5),
                              nn.Linear(256, config.NUM_CLASSES),
                              nn.LogSoftmax(dim=1)
                                )
    def forward(self, xb):
        return self.network(xb)
    
    def freeze(self):
        for param in self.network.parameters():
            param.requires_grad=False
        for param in self.network.fc.parameters():
            param.requires_grad=True
    def unfreeze(self):
        for param in self.network.parameters():
            param.requires_grad=True
            
def get_model():
    use_cuda = torch.cuda.is_available()
    DEVICE = torch.device('cuda' if use_cuda else 'cpu')
    model = LULC_Model()
    
    # Check if model file exists
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(f"""
Model file not found at: {config.MODEL_PATH}

To fix this, you need to:
1. Train a model using the provided Jupyter notebook: 'Land_Cover_Classification_using_Sentinel_2_Satellite_Imagery_and_Deep_Learning.ipynb'
2. Or download a pre-trained model and place it at: {config.MODEL_PATH}
3. Or update config.MODEL_PATH to point to your existing model file

The README.md mentions: "Run the notebook to generate the model."
        """)
    
    try:
        model.load_state_dict(torch.load(config.MODEL_PATH, map_location=lambda storage, loc: storage))
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {config.MODEL_PATH}: {str(e)}")

    return model