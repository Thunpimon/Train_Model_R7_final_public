"""
split_raw.py
แบ่ง raw_dataset เป็น train/val/test ก่อนทำ augmentation ใดๆ
เพื่อป้องกัน data leakage (ภาพต้นฉบับกับภาพ augment จากภาพเดียวกัน
ไปอยู่คนละ split)

รันไฟล์นี้เป็นลำดับแรกสุด ก่อน augment_train.py
"""

import splitfolders

input_folder = "raw_dataset"        # ข้อมูลดิบ ยังไม่ balance ไม่ augment
output_folder = "split_raw"         # ผลลัพธ์: split_raw/train, val, test

# splitfolders.ratio(
#     input_folder,
#     output=output_folder,
#     seed=42,
#     ratio=(0.7, 0.15, 0.15),
#     group_prefix=None,
#     move=False,
# )
splitfolders.fixed(
    input_folder,
    output=output_folder,
    seed=42,
    fixed=(16, 16),      # (val, test) -> ทุกคลาสจะได้ val=20 ภาพ, test=20 ภาพ เท่ากันหมด
    oversample=False,    # ถ้า True จะ oversample คลาสที่มีภาพน้อยกว่า fixed ให้ครบ (ระวังเรื่อง duplicate)
    group_prefix=None,
    move=False,
)


print("แบ่ง raw_dataset เป็น train/val/test เสร็จสมบูรณ์!")
print(f"ขั้นต่อไป: รัน augment_train.py เพื่อ balance/augment เฉพาะ {output_folder}/train")