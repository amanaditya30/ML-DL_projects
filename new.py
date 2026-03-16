import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---- Device ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Running on:", device)

# ---- Model definition (MUST match training) ----
model = models.resnet18(pretrained=False)
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 2),
    nn.Softmax(dim=1)
)
model = model.to(device)

# ---- Load weights ----
model.load_state_dict(torch.load(
    r"D:\AI Mini project (AI vs Real image)\resnet18_cifake_classifier.pth",
    map_location=device
))
model.eval()
print("✅ Model loaded successfully!")

# ---- Transform ----
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# ---- DATA PATHS ----
train_dir = r"D:\AI Mini project (AI vs Real image)\archive\train"
val_dir   = r"D:\AI Mini project (AI vs Real image)\archive\val"
test_dir  = r"D:\AI Mini project (AI vs Real image)\archive\test"

# ---- Load Datasets ----
train_data = datasets.ImageFolder(root=train_dir, transform=transform)
val_data   = datasets.ImageFolder(root=val_dir, transform=transform)
test_data  = datasets.ImageFolder(root=test_dir, transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_data, batch_size=32, shuffle=False)

class_names = list(test_data.class_to_idx.keys())
print("Classes:", class_names)

criterion = nn.CrossEntropyLoss()

# ---- FUNCTION: Evaluate loader ----
def evaluate(loader):
    model.eval()
    total_loss = 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = criterion(out, y)
            total_loss += loss.item()

            preds = out.argmax(1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    return total_loss / len(loader), acc

# ---- Compute TRAIN & VALIDATION metrics ----
train_loss, train_acc = evaluate(train_loader)
val_loss, val_acc = evaluate(val_loader)

print("\n====== TRAIN vs VALIDATION METRICS ======")
print(f"📘 Training Accuracy:    {train_acc*100:.2f}%")
print(f"📗 Validation Accuracy:  {val_acc*100:.2f}%")
print(f"📘 Training Loss:        {train_loss:.4f}")
print(f"📗 Validation Loss:      {val_loss:.4f}")

# ---- Evaluate TEST Performance ----
y_true, y_pred = [], []

with torch.no_grad():
    for X, y in tqdm(test_loader, desc="Evaluating Test Set"):
        X, y = X.to(device), y.to(device)
        preds = model(X).argmax(1)
        y_true.extend(y.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='weighted')
rec = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')

print("\n📊 Test Set Performance Metrics:")
print(f"✅ Accuracy:  {acc*100:.2f}%")
print(f"🎯 Precision: {prec:.4f}")
print(f"🔁 Recall:    {rec:.4f}")
print(f"💡 F1 Score:  {f1:.4f}")

# ---- Confusion Matrix ----
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Real vs AI Classifier")
plt.show()
