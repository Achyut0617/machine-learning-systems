# import sys
# import os

# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# import streamlit as st
# import torch
# from PIL import Image

# # Import modules
# from modules.utils import predict
# from modules.model_parallel import load_model as load_mp
# from modules.data_parallel import load_model as load_dp
# from modules.federated_model import load_model as load_fl

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# st.set_page_config(page_title="Pneumonia System", layout="centered")

# st.title("🩺 Pneumonia Detection System")

# # ---------------- SIDEBAR ----------------
# module = st.sidebar.selectbox(
#     "Select Module",
#     [
#         "Data Parallelism",
#         "Model Parallelism",
#         "Federated Learning",
#         "Adaptive Training",
#         "Elastic Inference",
#         "Evaluation"
#     ]
# )

# uploaded = st.file_uploader("Upload X-ray", type=["jpg","png","jpeg"])

# # ---------------- DATA PARALLEL ----------------
# if module == "Data Parallelism":
#     st.subheader("Data Parallel Model")

#     if uploaded:
#         model = load_dp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\data_parallel.pth", device)

#         img = Image.open(uploaded)
#         st.image(img, caption="Uploaded Image")

#         result = predict(model, img, device)

#         st.write("### Prediction")
#         st.write(result)

# # ---------------- MODEL PARALLEL ----------------
# elif module == "Model Parallelism":
#     st.subheader("Model Parallel Model")

#     if uploaded:
#         model = load_mp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\model_parallel.pth", device)

#         img = Image.open(uploaded)
#         st.image(img, caption="Uploaded Image")

#         result = predict(model, img, device)

#         st.write("### Prediction")
#         st.write(result)

# # ---------------- FEDERATED ----------------
# elif module == "Federated Learning":
#     st.subheader("Federated Learning Model")

#     if uploaded:
#         model = load_fl("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\fl_model.pth", device)

#         img = Image.open(uploaded)
#         st.image(img, caption="Uploaded Image")

#         result = predict(model, img, device)

#         st.write("### Prediction")
#         st.write(result)

# # ---------------- ADAPTIVE ----------------
# elif module == "Adaptive Training":
#     st.subheader("Adaptive Learning")

#     st.info("This module will allow continuous learning from new data.")

#     st.file_uploader("Upload new training data", accept_multiple_files=True)

#     st.warning("To be implemented by teammate.")

# # ---------------- ELASTIC ----------------
# elif module == "Elastic Inference":
#     st.subheader("Elastic Inference")

#     option = st.selectbox(
#         "Select Mode",
#         ["Fast (Light Model)", "Accurate (Full Model)"]
#     )

#     st.write(f"Selected Mode: {option}")

#     st.file_uploader("Upload X-ray")

#     st.warning("Model switching logic to be implemented.")

# # ---------------- EVALUATION ----------------
# elif module == "Evaluation":
#     st.subheader("Evaluation Module")

#     st.info("Compare model outputs and performance metrics.")

#     st.write("""
#     Metrics to include:
#     - Accuracy
#     - Precision
#     - Recall
#     - Confusion Matrix
#     """)

#     st.warning("Evaluation integration pending.")



#  second method 


# import sys
# import os
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# import streamlit as st
# import torch
# from PIL import Image
# from torchvision import transforms

# from modules.utils import predict
# from modules.model_parallel import load_model as load_mp
# from modules.data_parallel import load_model as load_dp
# from modules.federated_model import load_model as load_fl

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# st.title("🩺 Pneumonia Detection System")

# # ---------------- TRANSFORMS ----------------

# transform_dp = transforms.Compose([
#     transforms.Resize((128,128)),
#     transforms.Grayscale(1),
#     transforms.ToTensor(),
#     transforms.Normalize((0.5,), (0.5,))
# ])

# transform_mp = transforms.Compose([
#     transforms.Resize((224,224)),
#     transforms.ToTensor(),
#     transforms.Normalize([0.5]*3, [0.5]*3)
# ])

# # transform_fl = transforms.Compose([
# #     transforms.Resize((224,224)),
# #     transforms.ToTensor(),
# #     transforms.Normalize([0.5]*3, [0.5]*3)
# # ])
# transform_fl = transforms.Compose([
#     transforms.Resize((224,224)),
#     transforms.ToTensor(),
#     transforms.Normalize(
#         [0.485, 0.456, 0.406],   # ✅ ImageNet mean
#         [0.229, 0.224, 0.225]    # ✅ ImageNet std
#     )
# ])

# # ---------------- SIDEBAR ----------------

# module = st.sidebar.selectbox(
#     "Select Module",
#     [
#         "Data Parallelism",
#         "Model Parallelism",
#         "Federated Learning",
#         "Adaptive Training",
#         "Elastic Inference",
#         "Evaluation"
#     ]
# )

# uploaded = st.file_uploader("Upload X-ray", type=["jpg","png","jpeg"])

# # ---------------- MODULES ----------------

# if module == "Data Parallelism" and uploaded:
#     model = load_dp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\data_parallel.pth", device)
#     img = Image.open(uploaded)
#     st.image(img)
#     result = predict(model, img, device, transform_dp, mode="gray")
#     st.write(result)

# elif module == "Model Parallelism" and uploaded:
#     model = load_mp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\model_parallel.pth", device)
#     img = Image.open(uploaded)
#     st.image(img)
#     result = predict(model, img, device, transform_mp)
#     st.write(result)

# elif module == "Federated Learning" and uploaded:
#     model = load_fl("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\fl_model.pth", device)
#     img = Image.open(uploaded)
#     st.image(img)
#     result = predict(model, img, device, transform_fl, mode="rgb")
#     st.write(result)

# elif module == "Adaptive Training":
#     st.warning("To be implemented by teammate")

# elif module == "Elastic Inference":
#     st.warning("To be implemented by teammate")

# elif module == "Evaluation":
#     st.info("Evaluation module will compare model outputs")


# 3rd method 

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from modules.utils import predict
from modules.model_parallel import load_model as load_mp
from modules.data_parallel import load_model as load_dp
from modules.federated_model import load_model as load_fl

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.title("🩺 Pneumonia Detection System")

# ---------------- TRANSFORMS ----------------

transform_dp = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.Grayscale(1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

transform_mp = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

transform_fl = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- DECISION FUNCTIONS ----------------

def decide_dp(res):
    return "PNEUMONIA" if res["PNEUMONIA"] > 0.55 else "NORMAL"

def decide_mp(res):
    return "PNEUMONIA" if res["PNEUMONIA"] > 0.75 else "NORMAL"

def decide_fl(res):
    return "PNEUMONIA" if res["PNEUMONIA"] > 0.5 else "NORMAL"

# ---------------- SIDEBAR ----------------

module = st.sidebar.selectbox(
    "Select Module",
    [
        "Data Parallelism",
        "Model Parallelism",
        "Federated Learning",
        "Adaptive Training",
        "Elastic Inference",
        "Evaluation"
    ],  
    key="main_selector"
)

uploaded = st.file_uploader("Upload X-ray", type=["jpg","png","jpeg"])

# ---------------- DATA PARALLEL ----------------

if module == "Data Parallelism" and uploaded:
    model = load_dp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\data_parallel.pth", device)
    img = Image.open(uploaded)
    st.image(img)

    result = predict(model, img, device, transform_dp, mode="gray")

    label = decide_dp(result)
    conf = result[label]

    st.write(f"Prediction: {label}")
    st.write(f"Confidence: {conf:.2f}")

# ---------------- MODEL PARALLEL ----------------

elif module == "Model Parallelism" and uploaded:
    model = load_mp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\model_parallel.pth", device)
    img = Image.open(uploaded)
    st.image(img)

    result = predict(model, img, device, transform_mp, mode="rgb")

    label = decide_mp(result)
    conf = result[label]

    st.write(f"Prediction: {label}")
    st.write(f"Confidence: {conf:.2f}")

# ---------------- FEDERATED ----------------

elif module == "Federated Learning" and uploaded:
    model = load_fl("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\fl_model.pth", device)
    img = Image.open(uploaded)
    st.image(img)

    result = predict(model, img, device, transform_fl, mode="rgb")

    label = decide_fl(result)
    conf = result[label]

    st.write(f"Prediction: {label}")
    st.write(f"Confidence: {conf:.2f}")

# ---------------- ADAPTIVE ----------------

elif module == "Adaptive Training":
    st.warning("To be implemented by teammate")

# ---------------- ELASTIC ----------------

elif module == "Elastic Inference":
    st.warning("To be implemented by teammate")

# ---------------- EVALUATION ----------------

elif module == "Evaluation":
    st.subheader("📊 Model Comparison")

    if uploaded:
        img = Image.open(uploaded)
        st.image(img, width=300)

        # Load models
        model_dp = load_dp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\data_parallel.pth", device)
        model_mp = load_mp("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\model_parallel.pth", device)
        model_fl = load_fl("D:\\T.Y SEM 6\\DML\\Pneumonia_Final\\saved_models\\fl_model.pth", device)

        # Predictions
        res_dp = predict(model_dp, img, device, transform_dp, mode="gray")
        res_mp = predict(model_mp, img, device, transform_mp, mode="rgb")
        res_fl = predict(model_fl, img, device, transform_fl, mode="rgb")

        # Display
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("### Data Parallel")
            st.write(res_dp)

        with col2:
            st.markdown("### Model Parallel")
            st.write(res_mp)

        with col3:
            st.markdown("### Federated")
            st.write(res_fl)

        # -------- WEIGHTED DECISION --------
        scores = {
            "NORMAL": res_dp["NORMAL"] + res_mp["NORMAL"] + res_fl["NORMAL"],
            "PNEUMONIA": res_dp["PNEUMONIA"] + res_mp["PNEUMONIA"] + res_fl["PNEUMONIA"]
        }

        final = max(scores, key=scores.get)

        st.write("---")
        st.subheader("🧠 Final Decision")
        st.success(f"{final}")