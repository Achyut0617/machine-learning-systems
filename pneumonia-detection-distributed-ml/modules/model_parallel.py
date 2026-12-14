import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
    def forward(self,x): return self.layer(x)

class FeatureBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(32,64,3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
    def forward(self,x): return self.layer(x)

class DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*56*56,128),
            nn.ReLU()
        )
    def forward(self,x): return self.layer(x)

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(128,2)
    def forward(self,x): return self.layer(x)

class ModelParallel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = ConvBlock()
        self.feature = FeatureBlock()
        self.dense = DenseBlock()
        self.classifier = Classifier()

    def forward(self,x):
        x = self.conv(x)
        x = self.feature(x)
        x = self.dense(x)
        x = self.classifier(x)
        return x

def load_model(path, device):
    model = ModelParallel()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model


# import torch
# import torch.nn as nn

# class ConvBlock(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.layer = nn.Sequential(
#             nn.Conv2d(3,32,3,padding=1),
#             nn.ReLU(),
#             nn.MaxPool2d(2)
#         )
#     def forward(self,x): return self.layer(x)

# class FeatureBlock(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.layer = nn.Sequential(
#             nn.Conv2d(32,64,3,padding=1),
#             nn.ReLU(),
#             nn.MaxPool2d(2)
#         )
#     def forward(self,x): return self.layer(x)

# class DenseBlock(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.layer = nn.Sequential(
#             nn.Flatten(),
#             nn.Linear(64*56*56,128),
#             nn.ReLU()
#         )
#     def forward(self,x): return self.layer(x)

# class Classifier(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.layer = nn.Linear(128,2)
#     def forward(self,x): return self.layer(x)

# class ModelParallel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.conv = ConvBlock()
#         self.feature = FeatureBlock()
#         self.dense = DenseBlock()
#         self.classifier = Classifier()

#     def forward(self,x):
#         x = self.conv(x)
#         x = self.feature(x)
#         x = self.dense(x)
#         x = self.classifier(x)
#         return x

# def load_model(path, device):
#     model = ModelParallel()
#     model.load_state_dict(torch.load(path, map_location=device))
#     model.to(device)
#     model.eval()
#     return model