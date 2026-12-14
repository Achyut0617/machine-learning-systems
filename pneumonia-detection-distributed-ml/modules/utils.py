# import torch
# from torchvision import transforms
# from PIL import Image

# # Common transform
# transform = transforms.Compose([
#     transforms.Resize((224,224)),
#     transforms.Grayscale(3),
#     transforms.ToTensor(),
#     transforms.Normalize([0.5]*3, [0.5]*3)
# ])

# def predict(model, img, device):
#     img = img.convert("L")
#     img = transform(img).unsqueeze(0).to(device)

#     with torch.no_grad():
#         out = model(img)
#         probs = torch.softmax(out, dim=1)

#     return {
#         "NORMAL": float(probs[0][0]),
#         "PNEUMONIA": float(probs[0][1])
#     }


import torch


def predict(model, img, device, transform, mode="rgb"):
    if mode == "gray":
        img = img.convert("L")   # 1 channel
    else:
        img = img.convert("RGB") # 3 channel

    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(img)
        probs = torch.softmax(out, dim=1)

    return {
        "NORMAL": float(probs[0][0]),
        "PNEUMONIA": float(probs[0][1])
    }