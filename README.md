# Machine Learning Systems

Machine learning beyond a single notebook: how models are trained across devices,
how training is split between data, model and clients, and how models are tracked,
packaged and served (MLOps).

Each project is a standalone folder, merged here with its full commit history.

| Folder | Project | Focus | Stack | Original repo |
|---|---|---|---|---|
| [`pneumonia-detection-distributed-ml/`](pneumonia-detection-distributed-ml) | Chest X-ray pneumonia classifier trained three ways and compared | Data parallelism · model parallelism · federated learning | Python, PyTorch, torchvision, scikit-learn | [PneumoniaDetection-DistributedML](https://github.com/Achyut0617/PneumoniaDetection-DistributedML) |

## Roadmap

Topics this repo will grow into, one project folder each:

- **Distributed training**: multi-GPU training with PyTorch DDP, and scaling studies
- **Federated learning**: client simulation, aggregation strategies, non-IID data
- **MLOps**: experiment tracking (MLflow), data and model versioning, CI for models
- **Serving**: packaging a model behind an API, containerising it, monitoring drift
- **Classical and applied ML**: comparing model families on real datasets

## Layout

```
machine-learning-systems/
└── pneumonia-detection-distributed-ml/
    ├── modules/          # data-parallel, model-parallel and federated models
    ├── saved_models/     # trained weights (.pth)
    └── web/              # Streamlit front end (being reworked)
```

Each project folder has its own README with setup and run steps.
