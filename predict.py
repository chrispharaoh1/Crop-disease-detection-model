import torch
from torchvision import transforms
from PIL import Image
from model import DiseaseNet

# ====== SETTINGS ======
MODEL_PATH = "models/plant_disease_model.pth"
IMAGE_PATH = "maize.jpeg"
CLASSES = ["healthy", "diseased"]  # Update if needed

# ====== LOAD MODEL ======
model = DiseaseNet(num_classes=len(CLASSES))
state_dict = torch.load(MODEL_PATH, map_location="cpu")
model.load_state_dict(state_dict)
model.eval()

# ====== IMAGE PREPROCESSING ======
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# ====== LOAD AND PREDICT ======
img = Image.open(IMAGE_PATH).convert("RGB")
img_tensor = transform(img).unsqueeze(0)

with torch.no_grad():
    output = model(img_tensor)
    _, predicted = torch.max(output, 1)

print(f"🧠 Prediction: {CLASSES[predicted.item()]}")


