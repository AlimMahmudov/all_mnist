import io
import torch
import torch.nn as nn
from fastapi import UploadFile, HTTPException, File, APIRouter
from torchvision import transforms
from PIL import Image
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

cifar10_router = APIRouter(prefix="/cifar10", tags=["Cifar10"])

classes = ('airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')


class CheckImageCifar10(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            # Помни: CIFAR-10 имеет 10 выходных классов
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CheckImageCifar10()

MODEL_PATH = BASE_DIR / "ml" / "model_cifar10.pth"

try:
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"✅ Модель CIFAR-10 успешно загружена из {MODEL_PATH}")
except Exception as e:
    print(f"❌ Ошибка загрузки модели: {e}")


@cifar10_router.post("/predict/")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Файл должен быть изображением")

    try:
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            prob = torch.nn.functional.softmax(y_pred, dim=1)
            confidence, pred_idx = torch.max(prob, dim=1)

            label = classes[pred_idx.item()]

        return {
            "class_idx": pred_idx.item(),
            "label": label,
            "confidence": f"{confidence.item() * 100:.2f}%"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))