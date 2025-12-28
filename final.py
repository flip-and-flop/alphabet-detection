import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from pathlib import Path
from ultralytics import YOLO
from PIL import Image
import numpy as np
from gtts import gTTS

train_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.RandomRotation(5),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

test_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv_layers = nn.Sequential(
            # layer 1
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # layer 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # layer 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fully_connected = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        return self.fully_connected(x)

class TinyBoxDetector(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.pred = nn.Conv2d(512, 5, 1)

    def forward(self, x):
        x = self.backbone(x)
        x = self.pred(x)
        return x.permute(0, 2, 3, 1)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CNN(num_classes=26).to(device)
detect = TinyBoxDetector().to(device)

model.load_state_dict(torch.load('model.pth'))
detect.load_state_dict(torch.load('ssd.pth'))

def classify_letter(crop):
    crop = train_transform(crop)
    crop = crop.unsqueeze(0)
    crop = crop.to(device)
    
    with torch.no_grad():
        logits = model(crop)
        idx = logits.argmax(1).item()
    return chr(idx + ord('A'))

def decode_boxes(pred, img_w, img_h, conf_thresh=0.5):
    boxes = []

    S = pred.shape[0]

    for i in range(S):
        for j in range(S):
            x, y, w, h, conf = pred[i, j]

            if conf < conf_thresh:
                continue

            x = x * img_w
            y = y * img_h
            w = w * img_w
            h = h * img_h

            x1 = int(x - w / 2)
            y1 = int(y - h / 2)
            x2 = int(x + w / 2)
            y2 = int(y + h / 2)

            boxes.append((x1, y1, x2, y2))

    return boxes

def predict(img_bgr):
    h, w, _ = img_bgr.shape

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        pred = detect(img_tensor)[0].cpu()

    boxes = decode_boxes(pred, w, h)
    boxes = sorted(boxes, key=lambda b: b[0])

    letters = []

    for x1, y1, x2, y2 in boxes:
        crop = img_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        crop_pil = Image.fromarray(crop)
        letters.append(classify_letter(crop_pil))
    
    return "".join(letters)

def get_audio(text):
    obj = gTTS(text = text, lang = 'en', slow = False, tld = 'com.au')
    obj.save('audio.mp3')