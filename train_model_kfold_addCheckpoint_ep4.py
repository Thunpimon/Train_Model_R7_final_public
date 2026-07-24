"""
Training Pipeline: EfficientNet B0 + Stratified K-Fold Cross Validation
สำหรับงานจำแนกภาพดาราศาสตร์ดิบ (Good / Out_of_Focus / Tracking_Error /
Over_Saturated / No_Star / Satellite)

แนวคิดหลักของไฟล์นี้
---------------------
1. อ่านภาพ "จริง" ทั้งหมด (ไม่ใช่ภาพที่ augment เตรียมไว้ล่วงหน้า) จากโฟลเดอร์เดียว
   แยกเป็นโฟลเดอร์ย่อยตามชื่อคลาส (เหมือน ImageFolder ปกติ)
2. กันภาพจริงส่วนหนึ่งไว้เป็น "Test set" (hold-out) แบบตายตัว ไม่ยุ่งกับ K-Fold เลย
3. ภาพที่เหลือ (pool) จะถูกแบ่งด้วย StratifiedKFold เป็น N folds
   ในแต่ละ fold: train = augment สด (on-the-fly) ทุก epoch, val = ภาพจริงล้วน ห้าม augment
4. ใช้ WeightedRandomSampler จัดการ class imbalance ในฝั่ง train ของแต่ละ fold
   (แทนการ pre-generate ไฟล์ augmented ซ้ำๆ ซึ่งเสี่ยง data leakage เวลาแบ่ง fold)
5. หลังรน K-Fold ครบ จะสรุปผล mean/std ของแต่ละ fold
6. เทรนโมเดล "final" อีกรอบด้วยข้อมูล pool ทั้งหมด (ไม่แบ่ง fold แล้ว)
   แล้วประเมินครั้งเดียวกับ Test set ที่กันไว้ตั้งแต่ต้น -> นี่คือโมเดลที่เอาไปใช้งานจริง

=== CHECKPOINT / RESUME (เพิ่มใหม่) ===================================
- ทุก epoch จะ save checkpoint ลงไฟล์ "<run_tag>_checkpoint.pth"
  (เก็บ epoch, model state, optimizer state, scheduler state,
   best_val_acc, best_state, patience counter, history)
- เมื่อ run ใด (fold หรือ final) จบสมบูรณ์ (early-stop หรือครบ epoch) จะเขียน
  ไฟล์สถานะ "<run_tag>_status.json" -> {"completed": true, ...}
- ถ้าสคริปต์หลุดกลางทาง แค่รันไฟล์เดิมซ้ำ:
    * fold/final ที่ "completed": true อยู่แล้ว จะถูกข้ามไปเลย (โหลดผลเดิมมาใช้)
    * fold/final ที่กำลังทำค้างอยู่ (มี checkpoint แต่ยังไม่ completed)
      จะ resume ต่อจาก epoch ที่ค้างไว้ทันที (ไม่ต้องเริ่มนับ epoch ใหม่)
- ไม่ต้องแก้ค่า config ใดๆ ก่อน resume เพราะ StratifiedKFold ใช้ SEED คงที่
  ทำให้การแบ่ง fold ออกมาเหมือนเดิมทุกครั้งที่รันสคริปต์
========================================================================

โครงสร้างโฟลเดอร์ที่ต้องเตรียม
--------------------------------
raw_dataset/
    01_Good/            <- ภาพจริงทั้งหมดของคลาสนี้ (ไม่ต้อง augment ไว้ล่วงหน้า)
    02_Out_of_Focus/
    03_Tracking_Error/
    04_Over_Saturated/
    05_No_Star/
    06_Satellite/
"""

import os
import json
import time
import copy
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models, datasets
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIG — ปรับตรงนี้ได้ตามต้องการ
# ============================================================
RAW_DATA_DIR = "raw_dataset_640"          # โฟลเดอร์ภาพจริงทั้งหมด แยกตามคลาส
OUTPUT_DIR = "kfold_results"
MODEL_NAME = "eff_b0_kfold_r2_full"                 # ชื่อโมเดล/โฟลเดอร์ผลลัพธ์ (ใช้ชื่อเดียวกับไฟล์ .onnx)

IMG_SIZE = 640
BATCH_SIZE = 10
SEED = 42

N_FOLDS = 3 #จำนวน fold สำหรับ K-Fold (ยิ่งมาก ยิ่งใช้เวลานาน แต่ผลลัพธ์เสถียรขึ้น) เช่น 5 หรือ 10
TEST_HOLDOUT_PER_CLASS = 16           # ภาพจริงต่อคลาสที่กันไว้เป็น test (ไม่เข้า K-fold)

# epoch/patience สำหรับตอนรัน K-Fold (ควรตั้งให้เบากว่ารอบ final เพราะรันซ้ำ N_FOLDS ครั้ง)
FOLD_EPOCHS = 30
FOLD_PATIENCE = 8

# epoch/patience สำหรับตอนเทรนโมเดล final (ใช้ข้อมูลเต็ม pool)
FINAL_EPOCHS = 30
FINAL_PATIENCE = 15

LR = 0.001

# ค่า mean/std ที่คำนวณจาก dataset จริง (ของเดิมจาก compute_stats.py)
DATASET_MEAN = [0.353340744972229, 0.353340744972229, 0.353340744972229]
DATASET_STD = [0.13850915431976318, 0.13850915431976318, 0.13850915431976318]

# ตั้งเป็น True ถ้าต้องการบังคับเทรนใหม่ทั้งหมด (ไม่สน checkpoint/status เดิม)
FORCE_RESTART = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Dataset ที่ใช้ list ของ (path, label) โดยตรง
# แยกจาก ImageFolder ปกติ เพื่อให้เลือก subset ของ path ไปทำ fold ได้อิสระ
# ============================================================
class AstroImageDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples  # list of (path, label_idx)
        self.transform = transform
        self.loader = datasets.folder.default_loader

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self.loader(path)
        img = self.transform(img)
        return img, label


def build_transforms():
    """train_transform มี augmentation, val/test_transform ไม่มี (ต้องเป็นภาพจริงล้วน)"""
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomChoice([
            transforms.RandomRotation((0, 0)),
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270)),
        ]),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(DATASET_MEAN, DATASET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(DATASET_MEAN, DATASET_STD),
    ])
    return train_transform, eval_transform


def load_all_samples(data_dir):
    """โหลดรายชื่อไฟล์+label ทั้งหมดจากโฟลเดอร์ (แบบเดียวกับ ImageFolder) โดยไม่โหลดรูปเข้าหน่วยความจำ"""
    base = datasets.ImageFolder(data_dir)
    class_names = base.classes
    class_to_idx = base.class_to_idx
    samples = base.samples  # list of (path, label_idx)
    return samples, class_names, class_to_idx


def split_holdout_test(samples, n_classes, per_class, seed=SEED):
    """
    กันภาพจริงจำนวนคงที่ต่อคลาส (per_class) ไว้เป็น test set แบบตายตัว
    คืนค่า (pool_samples, test_samples)
    """
    rng = np.random.default_rng(seed)
    by_class = {c: [] for c in range(n_classes)}
    for path, label in samples:
        by_class[label].append((path, label))

    test_samples = []
    pool_samples = []
    for c, items in by_class.items():
        idx = np.arange(len(items))
        rng.shuffle(idx)
        n_test = min(per_class, len(items) // 3)  # กันไม่ให้คลาสเล็กมากถูกดึงไป test จนไม่เหลือ train
        if n_test < per_class:
            print(f"[คำเตือน] class idx {c} มีภาพจริงน้อย ({len(items)} ภาพ) "
                  f"-> ใช้ {n_test} ภาพ/test แทนที่จะเป็น {per_class}")
        test_idx = set(idx[:n_test])
        for i, item in enumerate(items):
            if i in test_idx:
                test_samples.append(item)
            else:
                pool_samples.append(item)
    return pool_samples, test_samples


def make_weighted_sampler(samples):
    labels = np.array([lbl for _, lbl in samples])
    class_counts = np.bincount(labels)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_model(num_classes):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model.to(device)


def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def evaluate_detailed(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    return all_labels, all_preds


# ============================================================
# CHECKPOINT / RESUME HELPERS
# ============================================================
def checkpoint_path_for(run_tag, save_dir):
    return os.path.join(save_dir, f"{run_tag}_checkpoint.pth")


def status_path_for(run_tag, save_dir):
    return os.path.join(save_dir, f"{run_tag}_status.json")


def load_run_status(run_tag, save_dir):
    """คืนค่า dict สถานะของ run นี้ ถ้าเคยรันจบสมบูรณ์แล้ว (completed=True), ไม่งั้นคืน None"""
    path = status_path_for(run_tag, save_dir)
    if FORCE_RESTART or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        status = json.load(f)
    if status.get("completed"):
        return status
    return None


def mark_run_completed(run_tag, save_dir, best_val_acc, history):
    with open(status_path_for(run_tag, save_dir), "w", encoding="utf-8") as f:
        json.dump({
            "completed": True,
            "run_tag": run_tag,
            "best_val_acc": best_val_acc,
            "n_epochs_ran": len(history["val_acc"]),
        }, f, indent=4, ensure_ascii=False)


def save_checkpoint(run_tag, save_dir, epoch, model, optimizer, scheduler,
                     best_val_acc, best_state, counter, history):
    ckpt = {
        "epoch": epoch,                       # epoch ล่าสุดที่ "ทำเสร็จแล้ว" (0-indexed)
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "best_state": best_state,
        "counter": counter,
        "history": history,
    }
    tmp_path = checkpoint_path_for(run_tag, save_dir) + ".tmp"
    final_path = checkpoint_path_for(run_tag, save_dir)
    # เขียนไฟล์ tmp ก่อนแล้วค่อย rename ทับ กัน checkpoint เสียหาย
    # ถ้าโปรแกรมถูกฆ่ากลางทางขณะ save (atomic write)
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, final_path)


def try_load_checkpoint(run_tag, save_dir, model, optimizer, scheduler):
    """ถ้ามี checkpoint ค้างอยู่ (run ที่ยังไม่ completed) ให้โหลดกลับมา resume"""
    path = checkpoint_path_for(run_tag, save_dir)
    if FORCE_RESTART or not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    print(f"[{run_tag}] พบ checkpoint ค้างอยู่ -> resume ต่อจาก epoch {ckpt['epoch'] + 2} "
          f"(best_val_acc เดิม = {ckpt['best_val_acc']:.4f})")
    return ckpt


def train_one_run(train_samples, val_samples, num_classes, epochs, patience,
                   train_transform, eval_transform, run_tag, save_dir):
    """
    เทรนโมเดล 1 รอบ (ใช้ทั้งกับแต่ละ fold และรอบ final)
    train_samples ถูก augment สดผ่าน train_transform ทุก epoch
    val_samples เป็นภาพจริงล้วน ประเมินด้วย eval_transform เท่านั้น

    รองรับ checkpoint/resume: ถ้า run นี้เคย "completed" แล้ว จะโหลดผลเดิมกลับมาใช้เลย
    ไม่เทรนซ้ำ ถ้ามี checkpoint ค้างอยู่ (ยังไม่ completed) จะ resume ต่อจาก epoch ที่ค้างไว้
    """
    # ---- ถ้า run นี้เคยรันจบสมบูรณ์แล้ว ให้ข้ามไปเลย โหลด best model + history เดิมมาใช้ ----
    status = load_run_status(run_tag, save_dir)
    if status is not None:
        print(f"[{run_tag}] เจอผลลัพธ์เดิมที่ completed แล้ว (best_val_acc={status['best_val_acc']:.4f}) "
              f"-> ข้ามการเทรน ใช้ผลเดิม")
        model = build_model(num_classes)
        best_path = os.path.join(save_dir, f"{run_tag}_best.pth")
        model.load_state_dict(torch.load(best_path, map_location=device))
        ckpt_path = checkpoint_path_for(run_tag, save_dir)
        history = {"train_loss": [], "val_acc": [], "lr": []}
        if os.path.exists(ckpt_path):
            history = torch.load(ckpt_path, map_location=device)["history"]
        return model, history, status["best_val_acc"]

    train_ds = AstroImageDataset(train_samples, train_transform)
    val_ds = AstroImageDataset(val_samples, eval_transform)

    sampler = make_weighted_sampler(train_samples)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                               num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=2, pin_memory=True)

    model = build_model(num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    best_val_acc = 0.0
    best_state = None
    counter = 0
    history = {"train_loss": [], "val_acc": [], "lr": []}
    start_epoch = 0

    # ---- resume จาก checkpoint ถ้ามีค้างอยู่ ----
    ckpt = try_load_checkpoint(run_tag, save_dir, model, optimizer, scheduler)
    if ckpt is not None:
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt["best_val_acc"]
        best_state = ckpt["best_state"]
        counter = ckpt["counter"]
        history = ckpt["history"]

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, leave=False)
        loop.set_description(f"[{run_tag}] Epoch [{epoch+1}/{epochs}]")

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
        val_acc = evaluate(model, val_loader)

        scheduler.step(val_acc)
        lr_after = optimizer.param_groups[0]['lr']

        history["train_loss"].append(avg_train_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr_after)

        print(f"[{run_tag}] Epoch {epoch+1} | Loss: {avg_train_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | LR: {lr_after:.6f}")

        stop_now = False
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            counter = 0
            # save best model ทันทีที่ดีขึ้น (กันเสียของถ้า crash ก่อนจบ run)
            torch.save(best_state, os.path.join(save_dir, f"{run_tag}_best.pth"))
        else:
            counter += 1
            if counter >= patience:
                print(f"[{run_tag}] !! Early stopping ที่ epoch {epoch+1} !!")
                stop_now = True

        # ---- save checkpoint ทุก epoch เพื่อให้ resume ได้ถ้าหลุดกลางทาง ----
        save_checkpoint(run_tag, save_dir, epoch, model, optimizer, scheduler,
                         best_val_acc, best_state, counter, history)

        if stop_now:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(save_dir, f"{run_tag}_best.pth"))

    # ---- run จบสมบูรณ์แล้ว (ครบ epoch หรือ early-stop) -> mark ว่า completed ----
    mark_run_completed(run_tag, save_dir, best_val_acc, history)

    return model, history, best_val_acc


def run_kfold(pool_samples, num_classes, class_names, train_transform, eval_transform, save_dir):
    labels = np.array([lbl for _, lbl in pool_samples])
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    fold_accs = []
    fold_histories = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\n===== Fold {fold+1}/{N_FOLDS} =====")
        train_samples = [pool_samples[i] for i in train_idx]
        val_samples = [pool_samples[i] for i in val_idx]

        _, history, best_val_acc = train_one_run(
            train_samples, val_samples, num_classes,
            FOLD_EPOCHS, FOLD_PATIENCE,
            train_transform, eval_transform,
            run_tag=f"fold{fold+1}", save_dir=save_dir,
        )
        fold_accs.append(best_val_acc)
        fold_histories.append(history)
        print(f"Fold {fold+1} best val_acc = {best_val_acc:.4f}")

    mean_acc = float(np.mean(fold_accs))
    std_acc = float(np.std(fold_accs))
    print(f"\n=== K-Fold Summary ({N_FOLDS} folds) ===")
    print(f"Val Acc ต่อ fold: {[round(a, 4) for a in fold_accs]}")
    print(f"Mean = {mean_acc:.4f}  |  SD = {std_acc:.4f}")

    with open(os.path.join(save_dir, "kfold_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "n_folds": N_FOLDS,
            "fold_val_acc": fold_accs,
            "mean_val_acc": mean_acc,
            "std_val_acc": std_acc,
            "fold_histories": fold_histories,
        }, f, indent=4, ensure_ascii=False)

    # กราฟเปรียบเทียบ val_acc ของแต่ละ fold ตาม epoch
    plt.figure(figsize=(8, 5))
    for i, h in enumerate(fold_histories):
        plt.plot(range(1, len(h["val_acc"]) + 1), h["val_acc"], label=f"Fold {i+1}")
    plt.axhline(y=mean_acc, color='black', linestyle='--', label=f"Mean = {mean_acc:.4f}")
    plt.title(f"K-Fold Validation Accuracy ({N_FOLDS} folds)")
    plt.xlabel("Epoch")
    plt.ylabel("Val Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "kfold_val_acc.png"))
    plt.close()

    return fold_accs, mean_acc, std_acc


def run_final_model(pool_samples, test_samples, num_classes, class_names,
                     train_transform, eval_transform, save_dir):
    """
    เทรนโมเดล final ด้วยข้อมูล pool ทั้งหมด (ไม่แบ่ง fold แล้ว)
    ใช้ test_samples (hold-out ตั้งแต่ต้น) ประเมินผลครั้งเดียวตอนจบ
    """
    print("\n===== เทรนโมเดล Final (ใช้ pool ทั้งหมด) =====")

    # ถ้า final เคยเทรน+ประเมิน test เสร็จสมบูรณ์แล้ว (มีไฟล์ final_full_result.json)
    # และไม่ได้ FORCE_RESTART ให้โหลดผลเดิมกลับมาแทนการรันซ้ำทั้งหมด (รวม export ONNX)
    full_result_path = os.path.join(save_dir, "final_full_result.json")
    if not FORCE_RESTART and os.path.exists(full_result_path):
        print("[final] เจอผลลัพธ์ final model เดิมที่ทำจบสมบูรณ์แล้ว (รวม test evaluation + onnx) "
              "-> ข้ามทั้งหมด ใช้ผลเดิม")
        with open(full_result_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # แบ่ง pool เล็กๆ (10%) ไว้ทำ early-stopping ระหว่างเทรน final
    labels = np.array([lbl for _, lbl in pool_samples])
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(skf.split(np.zeros(len(labels)), labels))
    train_samples = [pool_samples[i] for i in train_idx]
    val_samples = [pool_samples[i] for i in val_idx]

    model, history, best_val_acc = train_one_run(
        train_samples, val_samples, num_classes,
        FINAL_EPOCHS, FINAL_PATIENCE,
        train_transform, eval_transform,
        run_tag="final", save_dir=save_dir,
    )

    test_ds = AstroImageDataset(test_samples, eval_transform)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_acc = evaluate(model, test_loader)
    print(f"\n=== Final Model — Test Accuracy (hold-out, ใช้ครั้งเดียว): {test_acc:.4f} ===")

    test_labels, test_preds = evaluate_detailed(model, test_loader)
    report_str = classification_report(
        test_labels, test_preds, target_names=class_names, digits=4, zero_division=0
    )
    print(report_str)
    with open(os.path.join(save_dir, "final_classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"=== Classification Report (Hold-out Test Set) - {MODEL_NAME} ===\n\n")
        f.write(report_str)

    report_dict = classification_report(
        test_labels, test_preds, target_names=class_names, digits=4,
        zero_division=0, output_dict=True
    )
    cm = confusion_matrix(test_labels, test_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix (Hold-out Test) - {MODEL_NAME}')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "final_confusion_matrix.png"))
    plt.close()

    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(device)
    torch.onnx.export(
        model, dummy_input, os.path.join(save_dir, f"{MODEL_NAME}.onnx"),
        input_names=['input'], output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
        opset_version=17,
    )

    final_result = {
        "test_acc": test_acc,
        "best_val_acc": best_val_acc,
        "history": history,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }

    # เก็บผลลัพธ์แบบสมบูรณ์ไว้ ถ้ารันสคริปต์ซ้ำในอนาคตจะได้ข้ามขั้นตอนนี้ได้เลย
    with open(full_result_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False)

    return final_result


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_dir = os.path.join(OUTPUT_DIR, MODEL_NAME)
    os.makedirs(save_dir, exist_ok=True)

    if device.type == 'cuda':
        print(f"กำลังเทรนโดยใช้ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("กำลังเทรนโดยใช้ CPU (จะช้ามาก แนะนำให้ใช้ GPU)")

    samples, class_names, class_to_idx = load_all_samples(RAW_DATA_DIR)
    num_classes = len(class_names)
    print(f"พบทั้งหมด {num_classes} คลาส: {class_names}")
    print(f"จำนวนภาพจริงทั้งหมด: {len(samples)}")

    pool_samples, test_samples = split_holdout_test(
        samples, num_classes, TEST_HOLDOUT_PER_CLASS, seed=SEED
    )
    print(f"Pool (สำหรับ K-Fold): {len(pool_samples)} ภาพ | "
          f"Hold-out Test: {len(test_samples)} ภาพ")

    train_transform, eval_transform = build_transforms()

    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.time()

    # ---- ขั้นที่ 1: K-Fold เพื่อดูความเสถียรของโมเดล ----
    # (แต่ละ fold ที่เคย completed แล้วจะถูกข้ามอัตโนมัติ, fold ที่ค้างจะ resume ต่อ)
    fold_accs, mean_acc, std_acc = run_kfold(
        pool_samples, num_classes, class_names,
        train_transform, eval_transform, save_dir,
    )

    # ---- ขั้นที่ 2: เทรนโมเดล final ด้วยข้อมูลเต็ม แล้วประเมินกับ test hold-out ----
    # (ถ้า final เคยรันจบสมบูรณ์ทั้งหมดแล้ว รวมถึง export onnx จะข้ามไปเลย)
    final_result = run_final_model(
        pool_samples, test_samples, num_classes, class_names,
        train_transform, eval_transform, save_dir,
    )

    total_duration = time.time() - t0

    with open(os.path.join(save_dir, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump({"classes": class_names, "class_to_idx": class_to_idx},
                   f, indent=4, ensure_ascii=False)

    summary = {
        "model_info": {"architecture": "efficientnet_b0", "device": str(device),
                        "num_classes": num_classes},
        "environment": {"gpu_name": torch.cuda.get_device_name(0) if device.type == 'cuda' else "None"},
        "run_config": {
            "start_time": start_time,
            "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_duration_seconds": round(total_duration, 2),
            "n_folds": N_FOLDS,
            "fold_epochs": FOLD_EPOCHS,
            "fold_patience": FOLD_PATIENCE,
            "final_epochs": FINAL_EPOCHS,
            "final_patience": FINAL_PATIENCE,
            "batch_size": BATCH_SIZE,
            "img_size": IMG_SIZE,
            "lr": LR,
            "test_holdout_per_class": TEST_HOLDOUT_PER_CLASS,
        },
        "kfold_result": {
            "fold_val_acc": fold_accs,
            "mean_val_acc": mean_acc,
            "std_val_acc": std_acc,
        },
        "final_model_result": {
            "test_acc": final_result["test_acc"],
            "best_val_acc_during_final_training": final_result["best_val_acc"],
            "classification_report": final_result["classification_report"],
            "confusion_matrix": final_result["confusion_matrix"],
        },
        "class_to_idx": class_to_idx,
    }

    with open(os.path.join(save_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print(f"\nเสร็จสิ้นทั้งหมด! ผลลัพธ์ทั้งหมดอยู่ที่ {save_dir}")
    print(f"  - K-Fold: mean val_acc = {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"  - Final model test_acc (hold-out) = {final_result['test_acc']:.4f}")
    print(f"  - ไฟล์สำคัญ: run_summary.json, kfold_summary.json, "
          f"final_classification_report.txt, {MODEL_NAME}.onnx, class_names.json")


if __name__ == '__main__':
    main()