"""
check_dataset.py
เช็คจำนวนภาพในแต่ละคลาส (โฟลเดอร์ย่อย) ของ raw_dataset
เพื่อดูว่าคลาสไหนน้อยสุด ก่อนตัดสินใจตั้งค่า fixed (val, test) ใน split_raw.py
"""

import os
from pathlib import Path

input_folder = "raw_dataset"
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def count_images(folder):
    return sum(
        1 for f in Path(folder).iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    )

def main():
    if not os.path.isdir(input_folder):
        print(f"ไม่พบโฟลเดอร์ '{input_folder}'")
        return

    class_folders = sorted(
        d for d in os.listdir(input_folder)
        if os.path.isdir(os.path.join(input_folder, d))
    )

    if not class_folders:
        print(f"ไม่พบโฟลเดอร์ย่อย (class) ใน '{input_folder}'")
        return

    counts = {}
    for class_name in class_folders:
        class_path = os.path.join(input_folder, class_name)
        counts[class_name] = count_images(class_path)

    total = sum(counts.values())
    max_len = max(len(name) for name in counts)

    print(f"{'คลาส':<{max_len}}  จำนวนภาพ")
    print("-" * (max_len + 15))
    for class_name, cnt in sorted(counts.items(), key=lambda x: x[1]):
        print(f"{class_name:<{max_len}}  {cnt}")

    print("-" * (max_len + 15))
    print(f"รวมทั้งหมด: {total} ภาพ, {len(counts)} คลาส")

    min_class = min(counts, key=counts.get)
    max_class = max(counts, key=counts.get)
    print(f"\nคลาสน้อยสุด: {min_class} ({counts[min_class]} ภาพ)")
    print(f"คลาสมากสุด: {max_class} ({counts[max_class]} ภาพ)")
    print(f"อัตราส่วนความไม่สมดุล (max/min): {counts[max_class] / counts[min_class]:.2f} เท่า")

    # แนะนำค่า fixed คร่าวๆ จากคลาสที่น้อยสุด (กันเผื่อ train เหลือน้อยเกินไป)
    min_count = counts[min_class]
    suggested_val = max(1, int(min_count * 0.15))
    suggested_test = max(1, int(min_count * 0.15))
    remaining_train = min_count - suggested_val - suggested_test

    print(f"\n--- คำแนะนำเบื้องต้นสำหรับ splitfolders.fixed() ---")
    print(f"อิงจากคลาสน้อยสุด ({min_class} = {min_count} ภาพ):")
    print(f"  fixed=({suggested_val}, {suggested_test})")
    print(f"  -> train ของคลาสน้อยสุดจะเหลือประมาณ {remaining_train} ภาพ")
    if remaining_train < 20:
        print(f"  ⚠️ train เหลือน้อยมาก ลองพิจารณาลด fixed ลง หรือใช้ oversample=True")

if __name__ == "__main__":
    main()