import os

def check_dataset_distribution(dataset_path):
    # กำหนดชื่อโฟลเดอร์หลักที่ต้องการเช็ก (สามารถเพิ่ม-ลดได้)
    splits = ['train', 'val', 'test']
    
    # นามสกุลไฟล์รูปภาพที่ต้องการนับ (เพิ่มได้ตามต้องการ)
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    
    # 1. ค้นหาชื่อคลาสทั้งหมดที่มีใน Dataset เพื่อเตรียมสร้างตาราง
    all_classes = set()
    for split in splits:
        split_path = os.path.join(dataset_path, split)
        if os.path.exists(split_path):
            classes = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
            all_classes.update(classes)
    
    all_classes = sorted(list(all_classes))
    
    if not all_classes:
        print("ไม่พบโฟลเดอร์คลาสย่อยใน Dataset โปรดตรวจสอบ Path อีกครั้ง")
        return

    # 2. พิมพ์หัวตาราง
    print(f"{'Class Name':<20} | {'Train':<10} | {'Val':<10} | {'Test':<10} | {'Total':<10}")
    print("-" * 70)
    
    total_train = total_val = total_test = 0
    
    # 3. วนลูปนับไฟล์ทีละคลาส
    for cls in all_classes:
        counts = []
        row_total = 0
        for split in splits:
            class_path = os.path.join(dataset_path, split, cls)
            if os.path.exists(class_path):
                # นับเฉพาะไฟล์ที่ตรงกับนามสกุลรูปภาพ
                count = len([f for f in os.listdir(class_path) if f.lower().endswith(valid_extensions)])
            else:
                count = 0
            
            counts.append(count)
            row_total += count
        
        # เก็บผลรวมแยกตาม Split
        total_train += counts[0]
        total_val += counts[1]
        total_test += counts[2]
        
        # พิมพ์ข้อมูลของแต่ละคลาส
        print(f"{cls:<20} | {counts[0]:<10} | {counts[1]:<10} | {counts[2]:<10} | {row_total:<10}")
        
    # 4. พิมพ์ผลรวมทั้งหมดด้านล่างสุด
    print("-" * 70)
    grand_total = total_train + total_val + total_test
    print(f"{'TOTAL':<20} | {total_train:<10} | {total_val:<10} | {total_test:<10} | {grand_total:<10}")

# ==========================================
# วิธีการใช้งาน
# ==========================================
if __name__ == "__main__":
    # ใส่ Path ของโฟลเดอร์ Dataset ของคุณที่นี่
    dataset_path = r"D:\Internship\Train_Model_R7_final\final_dataset" 
    
    print(f"กำลังตรวจสอบ Dataset ที่: {dataset_path}\n")
    check_dataset_distribution(dataset_path)