import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. กำหนด device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. สร้างโครงสร้างโมเดล (เหมือนตอนเทรน)
model = models.efficientnet_b0(weights=None)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, 6)

# 3. โหลดโมเดลที่เทรนเสร็จแล้ว
model_path = r'D:\Internship\Train_Model_R4_addsat\models\model_eff_b0_8b_20e_lr1_640\best.pth'
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# 4. เตรียม Test DataLoader
test_transforms = transforms.Compose([
    transforms.Resize((640, 640)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder('final_dataset/test', test_transforms)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 5. รวบรวมผลลัพธ์
y_true = []
y_pred = []

print("กำลังประเมินผลโมเดล...")
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        
        y_true.extend(labels.numpy())
        y_pred.extend(predicted.cpu().numpy())

# 6. แสดงผลลัพธ์
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=test_dataset.classes))

# 7. สร้าง Confusion Matrix แบบรูปภาพและบันทึกไฟล์
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=test_dataset.classes, 
            yticklabels=test_dataset.classes)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

# บันทึกรูปภาพลงโฟลเดอร์ที่เก็บโมเดล
save_path = r'D:\Internship\Train_Model_R4_addsat\models\model_eff_b0_8b_20e_lr1_640\confusion_matrix.png'
plt.savefig(save_path)
print(f"บันทึกรูปภาพ Confusion Matrix เรียบร้อยแล้วที่: {save_path}")

plt.show()