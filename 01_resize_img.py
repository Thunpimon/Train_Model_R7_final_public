"""
Pre-resize Cache Script
------------------------
Resize ภาพทั้งหมดจาก raw_dataset (1024x1024) ให้เหลือ TARGET_SIZE (default 640x640)
แล้วเก็บเป็นไฟล์ใหม่ในโฟลเดอร์แยก (โครงสร้างโฟลเดอร์เหมือนเดิมทุกอย่าง)

ทำไมต้องทำ:
- ลดขนาดไฟล์ที่ต้องอ่านจาก HDD ทุก epoch (1024x1024 ~1MB -> 640x640 เล็กกว่าเยอะ)
- ไม่ต้อง decode+resize จากภาพใหญ่ซ้ำทุก epoch เหมือนตอนนี้
- รันครั้งเดียว ใช้ได้ตลอดทั้ง K-Fold + Final training

หลังรันเสร็จ ให้เปลี่ยน RAW_DATA_DIR ใน train_kfold.py
จาก "raw_dataset" เป็น "raw_dataset_640" (หรือชื่อ OUTPUT_DIR ที่ตั้งไว้ด้านล่าง)
"""

import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

SOURCE_DIR = "raw_dataset"          # โฟลเดอร์ภาพต้นฉบับ (1024x1024)
OUTPUT_DIR = "raw_dataset_640"      # โฟลเดอร์ปลายทาง (จะสร้างให้อัตโนมัติ)
TARGET_SIZE = (640, 640)
JPEG_QUALITY = 92                   # คุณภาพ JPEG (92 คือคุณภาพสูง แทบไม่เห็นความต่างจากต้นฉบับ)
NUM_THREADS = 4                     # การ resize เป็น CPU-bound งานเบา ใช้ thread ได้พอ ไม่ต้อง process

# นับเฉพาะไฟล์ที่ยังไม่เคย resize (เผื่อรันซ้ำ/รันต่อหลัง error กลางทาง)
SKIP_IF_EXISTS = True


def resize_one(args):
    src_path, dst_path = args
    if SKIP_IF_EXISTS and os.path.exists(dst_path):
        return "skipped"
    try:
        with Image.open(src_path) as img:
            img = img.convert("RGB")
            img = img.resize(TARGET_SIZE, Image.LANCZOS)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            img.save(dst_path, "JPEG", quality=JPEG_QUALITY)
        return "ok"
    except Exception as e:
        return f"error: {src_path} -> {e}"


def main():
    source = Path(SOURCE_DIR)
    if not source.exists():
        raise FileNotFoundError(f"ไม่พบโฟลเดอร์ {SOURCE_DIR} — เช็ค path ให้ถูกก่อน")

    tasks = []
    for class_dir in sorted(source.iterdir()):
        if not class_dir.is_dir():
            continue
        for img_path in class_dir.glob("*"):
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"):
                continue
            rel = img_path.relative_to(source)
            # เก็บเป็น .jpg เสมอ (ประหยัดพื้นที่กว่า png สำหรับภาพแบบนี้)
            dst = Path(OUTPUT_DIR) / rel.with_suffix(".jpg")
            tasks.append((str(img_path), str(dst)))

    print(f"พบภาพทั้งหมด {len(tasks)} ไฟล์ กำลัง resize เป็น {TARGET_SIZE} -> {OUTPUT_DIR}")

    ok, skipped, errors = 0, 0, []
    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = [executor.submit(resize_one, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Resizing"):
            result = f.result()
            if result == "ok":
                ok += 1
            elif result == "skipped":
                skipped += 1
            else:
                errors.append(result)

    print(f"\nเสร็จสิ้น: resize สำเร็จ {ok} ไฟล์ | ข้าม (มีอยู่แล้ว) {skipped} ไฟล์ | error {len(errors)} ไฟล์")
    if errors:
        print("ไฟล์ที่ error:")
        for e in errors[:20]:
            print(f"  - {e}")
        if len(errors) > 20:
            print(f"  ... และอีก {len(errors) - 20} ไฟล์")

    print(f"\nขั้นต่อไป: เปลี่ยน RAW_DATA_DIR ใน train_kfold.py เป็น \"{OUTPUT_DIR}\"")


if __name__ == "__main__":
    main()