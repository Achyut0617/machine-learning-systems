# import torch
# import torch.nn as nn
# from torchvision import models

# def load_model(path, device):
#     model = models.resnet18(pretrained=False)
#     model.fc = nn.Linear(model.fc.in_features, 2)

#     model.load_state_dict(torch.load(path, map_location=device))
#     model.to(device)
#     model.eval()

#     return model

import torch
import torch.nn as nn
from torchvision import models

def load_model(path, device):
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)

    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()

    return model