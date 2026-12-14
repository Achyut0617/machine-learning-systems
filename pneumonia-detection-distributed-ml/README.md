# Pneumonia Detection with Distributed ML

Classifies chest X-rays as **NORMAL** or **PNEUMONIA**, with one model trained
under each of three distributed-training strategies so they can be compared on the
same task.

| Strategy | Module | Model | Input | Saved weights |
|---|---|---|---|---|
| Data parallelism | `modules/data_parallel.py` | 3-block CNN (Conv 32→64→128, FC 128→2) | 1-channel 128×128 | `saved_models/data_parallel.pth` |
| Model parallelism | `modules/model_parallel.py` | CNN split into stages (`ConvBlock` → `FeatureBlock` → `DenseBlock` → `Classifier`) that can sit on different devices | 3-channel 224×224 | `saved_models/model_parallel.pth` |
| Federated learning | `modules/federated_model.py` | ResNet-18 with a 2-class head | 3-channel 224×224 | `saved_models/fl_model.pth` |

`modules/utils.py` runs inference and returns class probabilities;
`modules/evaluation.py` prints a scikit-learn classification report.

## Status

- The three models and their weights are in place.
- The Streamlit app in `web/app.py` is commented out while it is reworked.
- `adaptive_placeholder.py` and `elastic_placeholder.py` mark two planned modules:
  adaptive training and elastic inference.

## Run inference

```python
import torch
from PIL import Image
from torchvision import transforms
from modules.data_parallel import load_model
from modules.utils import predict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model("saved_models/data_parallel.pth", device)
tf = transforms.Compose([transforms.Resize((128, 128)), transforms.ToTensor()])
print(predict(model, Image.open("xray.jpg"), device, tf, mode="gray"))
```

Requires Python 3, PyTorch, torchvision, Pillow and scikit-learn. Uses a CUDA GPU
when one is available, otherwise the CPU.

> Research prototype only: not a medical device and not for diagnosis.
