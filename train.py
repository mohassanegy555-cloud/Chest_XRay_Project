import torch, torch.nn as nn, os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import cv2, numpy as np
from PIL import Image
from model import ChestCNN

# CLAHE Preprocessing
class CLAHE:
    def __call__(self, img):
        arr = np.array(img.convert('L'))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return Image.fromarray(clahe.apply(arr))

train_tf = transforms.Compose([
    CLAHE(), transforms.Resize((224,224)), transforms.Grayscale(1),
    transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
    transforms.ToTensor(), transforms.Normalize([0.5],[0.5])
])
test_tf = transforms.Compose([
    CLAHE(), transforms.Resize((224,224)), transforms.Grayscale(1),
    transforms.ToTensor(), transforms.Normalize([0.5],[0.5])
])

train_ds = datasets.ImageFolder('dataset/train', transform=train_tf)
val_ds = datasets.ImageFolder('dataset/val', transform=test_tf)
test_ds = datasets.ImageFolder('dataset/test', transform=test_tf)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)
test_loader = DataLoader(test_ds, batch_size=32)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = ChestCNN(3).to(device)
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

best = 0
for epoch in range(15):
    model.train()
    for x,y in train_loader:
        x,y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward(); opt.step()
    # Val
    model.eval(); correct=0; total=0
    with torch.no_grad():
        for x,y in val_loader:
            x,y = x.to(device), y.to(device)
            correct += (model(x).argmax(1)==y).sum().item()
            total += len(y)
    acc = correct/total*100
    print(f"Epoch {epoch+1} - Val Acc: {acc:.2f}%")
    if acc > best:
        best = acc
        torch.save(model.state_dict(), 'best_model.pth')
        print("Saved best_model.pth")

# Test
model.load_state_dict(torch.load('best_model.pth'))
model.eval(); correct=0; total=0
with torch.no_grad():
    for x,y in test_loader:
        x,y = x.to(device), y.to(device)
        correct += (model(x).argmax(1)==y).sum().item()
        total += len(y)
print(f"Test Accuracy: {correct/total*100:.2f}%")