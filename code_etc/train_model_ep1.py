import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
from datetime import datetime
import matplotlib.pyplot as plt

def run_training():
    # 1. ตั้งค่าพื้นฐานและ Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == 'cuda':
        print(f"กำลังเทรนโดยใช้ GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("กำลังเทรนโดยใช้ CPU")
        
    model_name = "model_eff_b0_16b_50e_lr2_640"
    save_dir = os.path.join("models", model_name)
    os.makedirs(save_dir, exist_ok=True)

    # 2. เตรียม Data
    data_transforms = transforms.Compose([
        transforms.Resize((640, 640)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    data_dir = 'final_dataset'
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, 'train'), data_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, 'val'), data_transforms)

    batch_size = 8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # 3. เตรียมโมเดล
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 6)
    model = model.to(device)

    lr = 0.001
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)

    # 4. เตรียมตัวแปรสำหรับ Early Stopping และ Logging
    epochs = 20
    patience = 20
    best_val_acc = 0.0
    counter = 0
    history = {"train_loss": [], "val_acc": []}
    epoch_times = []

    start_training_time = time.time()
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 5. เริ่มลูปการเทรน
    for epoch in range(epochs):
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
        
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                val_correct += (predicted == labels).sum().item()
                
        val_acc = val_correct / len(val_dataset)
        scheduler.step(val_acc)

        epoch_duration = time.time() - epoch_start_time
        epoch_times.append(epoch_duration)
        history["train_loss"].append(avg_train_loss)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch {epoch+1} | Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best.pth"))
            print(f"-> Epoch {epoch+1}: พบโมเดลที่ดีขึ้น! บันทึก best.pth แล้ว")
        else:
            counter += 1
            print(f"-> Epoch {epoch+1}: ประสิทธิภาพไม่ดีขึ้น... Counter: {counter}/{patience}")
            if counter >= patience:
                print(f"!! Early stopping triggered !!")
                break

    # 6. บันทึก Last และ Export ONNX
    torch.save(model.state_dict(), os.path.join(save_dir, "last.pth"))
    
    if os.path.exists(os.path.join(save_dir, "best.pth")):
        model.load_state_dict(torch.load(os.path.join(save_dir, "best.pth")))
    
    dummy_input = torch.randn(1, 3, 640, 640).to(device)
    torch.onnx.export(model, dummy_input, os.path.join(save_dir, f"{model_name}.onnx"), 
                      input_names=['input'], output_names=['output'], 
                      dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})

    # 7. บันทึก Metrics และสร้างกราฟ
    total_duration = time.time() - start_training_time
    metrics = {
        "model_info": {"architecture": "efficientnet_b0", "device": str(device)},
        "environment": {"gpu_name": torch.cuda.get_device_name(0) if device.type == 'cuda' else "None"},
        "training_config": {
            "start_time": start_time,
            "end_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_duration_seconds": round(total_duration, 2),
            "epochs_run": epoch + 1,
            "batch_size": batch_size,
            "lr": lr,
            "optimizer": "Adam",
            "patience": patience
        },
        "epoch_details": {"time_per_epoch": [round(t, 2) for t in epoch_times]},
        "final_best_val_acc": best_val_acc,
        "history": history
    }
    
    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    
    # พล็อตกราฟ
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(history["train_loss"]) + 1), history["train_loss"], label='Training Loss', color='red')
    plt.title('Training Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(history["val_acc"]) + 1), history["val_acc"], label='Validation Accuracy', color='blue')
    plt.title('Validation Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_history.png"))
    print(f"เสร็จสิ้น! บันทึกผลลัพธ์ทั้งหมดที่ {save_dir}")

if __name__ == '__main__':
    run_training()