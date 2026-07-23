import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# 1. ตั้งค่าพื้นฐาน (ต้องเหมือนตอนเทรน)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ['0_Good', '1_Out_of_Focus', '2_Tracking_Error', '3_Over_Saturated', '4_No_Star']

# 2. สร้างโครงสร้างโมเดลและโหลดน้ำหนัก (Weights)
model = models.efficientnet_b0(weights=None)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, 5)

# ระบุ path ที่เก็บโมเดล .pth ของคุณ
model_path = r'D:\Internship\Train_Model_R4_editdata\models\model_efficientnet_b0_16b_50e_r2\best.pth'
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# 3. เตรียมฟังก์ชันแปลงภาพ (ต้องเหมือนตอนเทรนเป๊ะๆ)
predict_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict_image(image_path):
    # โหลดรูปภาพ
    img = Image.open(image_path).convert('RGB')
    
    # แปลงภาพเป็น Tensor และส่งเข้า GPU
    img_tensor = predict_transform(img).unsqueeze(0).to(device)
    
    # ทำนายผล
    with torch.no_grad():
        outputs = model(img_tensor)
        # คำนวณค่าความมั่นใจ (Confidence Score) เป็นเปอร์เซ็นต์
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    #     confidence, predicted = torch.max(probabilities, 1)
        
    # return class_names[predicted.item()], confidence.item() * 100
    # ใช้ topk ดึง 5 อันดับแรก
        probs, indices = torch.topk(probabilities, 5)
        
    return probs.squeeze().cpu().numpy(), indices.squeeze().cpu().numpy()

# --- ส่วนทดสอบใช้งาน ---
# เปลี่ยนชื่อไฟล์ตรงนี้ได้เลยครับ!
img_path = r'D:\Internship\Train_Model_R4_editdata\260604ANWK_1_4.png' 

if os.path.exists(img_path):
    # label, conf = predict_image(img_path)
    probs, indices = predict_image(img_path)
    print(f"ภาพ: {img_path}")
    print("-" * 30)
    for i in range(5):
        label = class_names[indices[i]]
        score = probs[i] * 100
        print(f"อันดับ {i+1}: {label} | มั่นใจ {score:.2f}%")
else:
    print(f"ไม่พบไฟล์รูปภาพชื่อ {img_path} กรุณาตรวจสอบ Path อีกครั้งครับ")