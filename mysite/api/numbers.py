from fastapi import FastAPI, UploadFile, HTTPException, File, APIRouter
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

numbers_router = APIRouter(prefix="/numbers", tags=["Numbers"])

MODEL_PATH = BASE_DIR / "ml" / "model.pth"

class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 14 * 14, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

check_image_app = FastAPI()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CheckImage()
torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

@numbers_router.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(status_code=400, detail="Файл кошулган жок")

        img = Image.open(io.BytesIO(image_bytes))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {"Answer": pred}




    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

