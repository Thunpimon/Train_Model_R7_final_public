"""
augment_train.py
Balance และ augment ข้อมูล "เฉพาะ train set" ที่ได้จาก split_raw.py
val และ test จะถูกคัดลอกตรงๆ โดยไม่ augment/balance
(เพื่อให้สะท้อนข้อมูลจริงตอนประเมินผล ไม่ทำให้ accuracy สูงเกินจริง)

รันหลังจาก split_raw.py เท่านั้น
"""

import os
import shutil
import random
from PIL import Image
from torchvision import transforms

# ========== Configuration ==========
split_dir = "split_raw"          # ผลลัพธ์จาก split_raw.py (มี train/val/test)
final_dir = "final_dataset"      # โฟลเดอร์สุดท้ายที่จะเอาไปเทรน
target_minority_count = 800      # เป้าหมายจำนวนรูปต่อคลาส minority (เฉพาะใน train)
target_good_count = 2000         # จำกัดจำนวน Good (เฉพาะใน train)
SEED = 42

classes = ['01_Good', '02_Out_of_Focus', '03_Tracking_Error', '04_Over_Saturated', '05_No_Star', '06_Satellite']

random.seed(SEED)

if os.path.exists(final_dir):
    shutil.rmtree(final_dir)
    print(f"ลบโฟลเดอร์เก่า {final_dir} เรียบร้อย")

minority_transform = transforms.Compose([
    transforms.RandomRotation(degrees=180, fill=None),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
])


def copy_as_is(src_dir, dst_dir):
    """คัดลอกทุกไฟล์ตรงๆ ไม่มี augment/balance (ใช้กับ val, test)"""
    os.makedirs(dst_dir, exist_ok=True)
    images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    for img_name in images:
        shutil.copy(os.path.join(src_dir, img_name), os.path.join(dst_dir, img_name))
    return len(images)


def process_train(src_dir, dst_dir, cls):
    """Balance/augment เฉพาะ train set"""
    os.makedirs(dst_dir, exist_ok=True)
    images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not images:
        print(f"  [คำเตือน] {cls}/train ไม่มีภาพเลย ข้าม")
        return

    if cls == '01_Good':
        selected_images = random.sample(images, min(len(images), target_good_count))
        for img_name in selected_images:
            shutil.copy(os.path.join(src_dir, img_name), os.path.join(dst_dir, img_name))
        print(f"  train/{cls}: คัดลอก {len(selected_images)} รูป")
        return

    # คัดลอกต้นฉบับก่อน
    for img_name in images:
        shutil.copy(os.path.join(src_dir, img_name), os.path.join(dst_dir, img_name))

    count = len(images)
    if count >= target_minority_count:
        print(f"  train/{cls}: มีครบ {count} รูปแล้ว ไม่ต้อง augment เพิ่ม")
        return

    img_index = 0
    while count < target_minority_count:
        img_name = images[img_index % len(images)]
        img_index += 1

        img = Image.open(os.path.join(src_dir, img_name)).convert('RGB')
        augmented_img = minority_transform(img)

        new_name = f"aug_{count}_{img_name}"
        augmented_img.save(os.path.join(dst_dir, new_name))
        count += 1

    print(f"  train/{cls}: รวมทั้งหมด {count} รูป (augment เพิ่ม)")


for cls in classes:
    print(f"กำลังประมวลผลคลาส: {cls}")

    # train: balance + augment
    process_train(
        os.path.join(split_dir, "train", cls),
        os.path.join(final_dir, "train", cls),
        cls,
    )

    # val, test: คัดลอกตรงๆ ไม่ augment ไม่ balance
    n_val = copy_as_is(os.path.join(split_dir, "val", cls), os.path.join(final_dir, "val", cls))
    n_test = copy_as_is(os.path.join(split_dir, "test", cls), os.path.join(final_dir, "test", cls))
    print(f"  val/{cls}: {n_val} รูป | test/{cls}: {n_test} รูป")

print("\nเตรียมข้อมูลเสร็จสมบูรณ์! โฟลเดอร์พร้อมใช้เทรน:", final_dir)