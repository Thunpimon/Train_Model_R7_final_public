import torch
import cv2
import os
import numpy as np
from torchvision.models import efficientnet_b0
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# 1. โหลดสถาปัตยกรรมและน้ำหนัก (Weights) ของโมเดล
model = efficientnet_b0(num_classes=6)
# สมมติว่าไฟล์โมเดลของคุณชื่อ best_model.pth
# model.load_state_dict(torch.load(r"D:\Internship\Train_Model_R7_final\models\model_eff_b0_8b_50e_lr1_640_delseed\best.pth"))
model.load_state_dict(torch.load(r"D:\Internship\Train_Model_R7_final\kfold_results\eff_b0_kfold_add_focal_r2\final_best.pth", weights_only=True))
model.eval()

# 2. กำหนดเลเยอร์ที่ต้องการดึงสายตาของโมเดลมาดู
# สำหรับ EfficientNet-B0 ปกติเลเยอร์สุดท้ายจะอยู่ใน features[-1]
target_layers = [model.features[-1]]

# 3. เตรียมรูปภาพที่ต้องการทดสอบ (เช่น ภาพที่มันทายผิด)
image_path = r"D:\Internship\Train_Model_R7_final\test_img\260713SB0L_176.png"
rgb_img = cv2.imread(image_path, 1)[:, :, ::-1] # อ่านภาพและแปลงเป็น RGB
rgb_img = np.float32(rgb_img) / 255

# แปลงภาพเป็น Tensor และทำ Normalization (ใช้ค่า Mean/Std จาก Log การเทรนเดิมของคุณ)
input_tensor = torch.tensor(rgb_img).permute(2, 0, 1).unsqueeze(0)
input_tensor[0, 0, :, :] = (input_tensor[0, 0, :, :] - 0.3533) / 0.1385
input_tensor[0, 1, :, :] = (input_tensor[0, 1, :, :] - 0.3533) / 0.1385
input_tensor[0, 2, :, :] = (input_tensor[0, 2, :, :] - 0.3533) / 0.1385

# 4. เรียกใช้งาน Grad-CAM
cam = GradCAM(model=model, target_layers=target_layers)

# กำหนดคลาสที่ต้องการดู เช่น อยากรู้ว่าทำไมมันถึงคิดว่าเป็น Satellite (คลาส 5)
# ถ้าไม่กำหนด (targets=None) มันจะเอาคลาสที่มันทำนายได้คะแนนสูงสุดมาวาด
# targets = [ClassifierOutputTarget(5)] 
# targets = None
targets = [ClassifierOutputTarget(3)]  # กำหนดคลาสที่ต้องการดู เช่น อยากรู้ว่าทำไมมันถึงคิดว่าเป็น Over Saturated (คลาส 3) 

# 5. สร้าง Heatmap และซ้อนทับบนรูปเดิม
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
grayscale_cam = grayscale_cam[0, :]

# รวม Heatmap เข้ากับรูปต้นฉบับ
visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

# บันทึกหรือแสดงผล
# cv2.imwrite('cam_result1.jpg', visualization[:, :, ::-1])

# 1. กำหนดที่อยู่โฟลเดอร์ที่คุณต้องการเซฟ (เปลี่ยนชื่อและที่อยู่ได้ตามต้องการ)
save_folder = r"D:\Internship\Train_Model_R7_final\gradcam_results"

# 2. เช็คว่าโฟลเดอร์นี้มีหรือยัง? ถ้ายังไม่มี คำสั่งนี้จะสร้างโฟลเดอร์ให้โดยอัตโนมัติ
os.makedirs(save_folder, exist_ok=True)

# 3. นำชื่อโฟลเดอร์มาประกอบรวมกับชื่อไฟล์รูป (จะรันออกเป็น D:\...\gradcam_results\cam_result1.jpg)
save_path = os.path.join(save_folder, 'cam_result1_focal_r2.jpg')

# 4. บันทึกหรือแสดงผล
cv2.imwrite(save_path, visualization[:, :, ::-1])
print(f"บันทึกรูปภาพสำเร็จ! ลองเข้าไปดูที่: {save_path}")