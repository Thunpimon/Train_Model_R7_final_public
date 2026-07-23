import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def evaluate(model, loader, device):
    """คำนวณ accuracy ของโมเดลบน dataloader ที่กำหนด (ใช้ได้ทั้ง val และ test)"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def evaluate_detailed(model, loader, device):
    """ประเมินผลแบบละเอียด คืนค่า predictions/labels ทั้งหมด ใช้สำหรับทำ confusion matrix และ classification report"""
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    return all_labels, all_preds


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_acc, counter, history, epoch_times):
    """บันทึก checkpoint แบบเต็ม (model + optimizer + scheduler + สถานะการเทรน) สำหรับใช้ resume ต่อ"""
    torch.save({
        "epoch": epoch,                    # epoch ล่าสุดที่เทรนเสร็จแล้ว (0-indexed)
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "counter": counter,                # early stopping counter
        "history": history,
        "epoch_times": epoch_times,
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    """โหลด checkpoint กลับมาเพื่อ resume การเทรนต่อจากจุดที่ค้างไว้"""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


def run_training():
    # 1. ตั้งค่าพื้นฐานและ Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        print(f"กำลังเทรนโดยใช้ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("กำลังเทรนโดยใช้ CPU")

    model_name = "model_eff_b0_8b_50e_lr1_640_newnorm"
    save_dir = os.path.join("models", model_name)
    os.makedirs(save_dir, exist_ok=True)

    checkpoint_path = os.path.join(save_dir, "last_checkpoint.pth")

    # 2. เตรียม Data
    # normalize ด้วยค่า mean/std ที่คำนวณจาก dataset จริง (แทนค่า ImageNet default)
    # คำนวณจาก compute_stats.py แล้ว เพราะภาพเป็น grayscale-based star field ไม่ใช่ภาพถ่ายทั่วไป
    DATASET_MEAN = [0.353340744972229, 0.353340744972229, 0.353340744972229]
    DATASET_STD = [0.13850915431976318, 0.13850915431976318, 0.13850915431976318]

    data_transforms = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
        transforms.Normalize(DATASET_MEAN, DATASET_STD)
    ])

    data_dir = 'final_dataset'
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), data_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), data_transforms)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, 'test'), data_transforms)

    # เช็คว่า mapping class เหมือนกันทุก split (ป้องกันกรณีบางคลาสไม่มีภาพใน split ใด split หนึ่ง
    # ทำให้ ImageFolder assign index ไม่ตรงกัน)
    assert train_dataset.class_to_idx == val_dataset.class_to_idx == test_dataset.class_to_idx, \
        "class_to_idx ของ train/val/test ไม่ตรงกัน! เช็คว่าทุกคลาสมีภาพครบทุก split"

    class_to_idx = train_dataset.class_to_idx
    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"พบทั้งหมด {num_classes} คลาส: {class_names}")

    batch_size = 8

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # 3. เตรียมโมเดล
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model = model.to(device)

    lr = 0.001
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # 4. เตรียมตัวแปรสำหรับ Early Stopping และ Logging
    epochs = 50
    patience = 15  # ต้องน้อยกว่า epochs เพื่อให้ early stopping มีผลจริง
    best_val_acc = 0.0
    counter = 0
    history = {"train_loss": [], "val_acc": [], "lr": []}
    epoch_times = []
    start_epoch = 0  # epoch ที่จะเริ่มเทรน (0-indexed) ปกติเริ่มที่ 0 ยกเว้น resume

    # 4.1 เช็คว่ามี checkpoint ค้างอยู่ไหม ถ้ามีให้โหลดกลับมาเพื่อเทรนต่อ
    if os.path.exists(checkpoint_path):
        print(f"พบ checkpoint เดิมที่ {checkpoint_path} กำลังโหลดเพื่อเทรนต่อ...")
        checkpoint = load_checkpoint(checkpoint_path, model, optimizer, scheduler, device)
        start_epoch = checkpoint["epoch"] + 1  # เริ่ม epoch ถัดไปจากที่ค้างไว้
        best_val_acc = checkpoint["best_val_acc"]
        counter = checkpoint["counter"]
        history = checkpoint["history"]
        epoch_times = checkpoint["epoch_times"]
        print(f"-> resume จาก epoch {start_epoch + 1} | best_val_acc เดิม: {best_val_acc:.4f} | "
              f"early-stop counter เดิม: {counter}/{patience}")
    else:
        print("ไม่พบ checkpoint เดิม เริ่มเทรนใหม่ตั้งแต่ epoch 1")

    start_training_time = time.time()
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 5. เริ่มลูปการเทรน (เริ่มจาก start_epoch แทน 0 เผื่อกรณี resume)
    last_epoch = start_epoch
    for epoch in range(start_epoch, epochs):
        last_epoch = epoch
        epoch_start_time = time.time()
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, leave=True)
        loop.set_description(f"Epoch [{epoch+1}/{epochs}]")

        for inputs, labels in loop:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_train_loss = running_loss / len(train_loader)

        val_acc = evaluate(model, val_loader, device)

        lr_before = optimizer.param_groups[0]['lr']
        scheduler.step(val_acc)
        lr_after = optimizer.param_groups[0]['lr']
        if lr_after != lr_before:
            print(f"-> Learning rate ลดลง: {lr_before:.6f} -> {lr_after:.6f}")

        epoch_duration = time.time() - epoch_start_time
        epoch_times.append(epoch_duration)
        history["train_loss"].append(avg_train_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr_after)

        print(f"Epoch {epoch+1} | Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {lr_after:.6f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best.pth"))
            print(f"-> Epoch {epoch+1}: พบโมเดลที่ดีขึ้น! บันทึก best.pth แล้ว")
        else:
            counter += 1
            print(f"-> Epoch {epoch+1}: ประสิทธิภาพไม่ดีขึ้น... Counter: {counter}/{patience}")

        # บันทึก checkpoint แบบเต็มทุก epoch (ทับไฟล์เดิม) เพื่อให้ resume ได้จากจุดล่าสุดเสมอ
        # ถ้าไฟดับ/เครื่องแฮงก์/โดนปิดกลางทาง จะเสียแค่ progress ของ epoch ปัจจุบันเท่านั้น
        save_checkpoint(
            checkpoint_path, model, optimizer, scheduler,
            epoch, best_val_acc, counter, history, epoch_times
        )

        if counter >= patience:
            print(f"!! Early stopping triggered !!")
            break

    # 6. บันทึก Last, โหลด Best กลับมา, ประเมิน Test, และ Export ONNX
    torch.save(model.state_dict(), os.path.join(save_dir, "last.pth"))

    if os.path.exists(os.path.join(save_dir, "best.pth")):
        model.load_state_dict(torch.load(os.path.join(save_dir, "best.pth"), map_location=device))
        print("โหลด best.pth กลับมาเรียบร้อย ใช้สำหรับประเมิน test set และ export ONNX")

    # ประเมินผลบน test set ด้วย best model เท่านั้น (ใช้ครั้งเดียวตอนจบ ไม่ใช้ระหว่างเทรน)
    test_acc = evaluate(model, test_loader, device)
    print(f"\n=== Test Accuracy (best model): {test_acc:.4f} ===\n")

    # 6.1 ประเมินผลแบบละเอียด: confusion matrix + classification report
    test_labels, test_preds = evaluate_detailed(model, test_loader, device)

    report_str = classification_report(
        test_labels, test_preds, target_names=class_names, digits=4, zero_division=0
    )
    print(report_str)
    with open(os.path.join(save_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"=== Classification Report (Test Set) - {model_name} ===\n\n")
        f.write(report_str)

    # เก็บ report แบบ dict ไว้ใน metrics.json ด้วย เผื่อใช้ต่อทาง code
    report_dict = classification_report(
        test_labels, test_preds, target_names=class_names, digits=4,
        zero_division=0, output_dict=True
    )

    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix (Test Set) - {model_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"))
    plt.close()

    dummy_input = torch.randn(1, 3, 640, 640).to(device)
    torch.onnx.export(
        model, dummy_input, os.path.join(save_dir, f"{model_name}.onnx"),
        input_names=['input'], output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        opset_version=17,
    )

    # บันทึก class mapping แยกไฟล์ ใช้ตอน inference/deploy เพื่อแปลง index -> ชื่อคลาส
    with open(os.path.join(save_dir, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"classes": class_names, "class_to_idx": class_to_idx},
            f, indent=4, ensure_ascii=False
        )

    # 7. บันทึก Metrics และสร้างกราฟ
    total_duration = time.time() - start_training_time
    metrics = {
        "model_info": {"architecture": "efficientnet_b0", "device": str(device), "num_classes": num_classes},
        "environment": {"gpu_name": torch.cuda.get_device_name(0) if device.type == 'cuda' else "None"},
        "training_config": {
            "start_time": start_time,
            "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_duration_seconds": round(total_duration, 2),
            "epochs_run": last_epoch + 1,
            "batch_size": batch_size,
            "lr": lr,
            "optimizer": "Adam",
            "patience": patience,
            "normalize_mean": DATASET_MEAN,
            "normalize_std": DATASET_STD,
        },
        "epoch_details": {"time_per_epoch": [round(t, 2) for t in epoch_times]},
        "final_best_val_acc": best_val_acc,
        "final_test_acc": test_acc,
        "class_to_idx": class_to_idx,
        "history": history,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }

    with open(os.path.join(save_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    # พล็อตกราฟ train loss / val accuracy
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(history["train_loss"]) + 1), history["train_loss"], label='Training Loss', color='red')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(history["val_acc"]) + 1), history["val_acc"], label='Validation Accuracy', color='blue')
    plt.axhline(y=test_acc, color='green', linestyle='--', label=f'Test Acc ({test_acc:.4f})')
    plt.title('Validation / Test Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_history.png"))
    plt.close()

    # ลบ checkpoint ทิ้งเมื่อเทรนเสร็จสมบูรณ์แล้ว (ไม่ต้อง resume อีกต่อไป)
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print("ลบ last_checkpoint.pth แล้ว (เทรนเสร็จสมบูรณ์)")

    print(f"เสร็จสิ้น! บันทึกผลลัพธ์ทั้งหมดที่ {save_dir}")
    print(f"  - best.pth / last.pth")
    print(f"  - {model_name}.onnx")
    print(f"  - class_names.json (สำคัญสำหรับ inference)")
    print(f"  - metrics.json, training_history.png")
    print(f"  - classification_report.txt, confusion_matrix.png")


if __name__ == '__main__':
    run_training()