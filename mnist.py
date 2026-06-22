"""
手写数字识别 MNIST — PyTorch 入门实战
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# 1. 超参数设置（你可以随便改这些数值）
# ============================================================
BATCH_SIZE = 64        # 每批多少张图
EPOCHS = 5             # 训练几轮
LR = 0.001             # 学习率
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"使用设备: {DEVICE}")

# ============================================================
# 2. 加载 MNIST 数据集
# ============================================================
transform = transforms.Compose([
    transforms.ToTensor(),                              # 图片 → Tensor，像素值 0~1
    transforms.Normalize((0.1307,), (0.3081,))          # 标准化（MNIST 的均值和标准差）
])

train_dataset = datasets.MNIST(
    root='./data', train=True, download=True, transform=transform
)
test_dataset = datasets.MNIST(
    root='./data', train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"训练集: {len(train_dataset)} 张图")
print(f"测试集: {len(test_dataset)} 张图")

# ============================================================
# 3. 定义网络结构（你之前学的 LeNet，稍作调整）
# ============================================================
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 卷积层
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)   # 1→32通道，保持尺寸
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)  # 32→64通道
        # 池化层（2×2 最大池化，每池化一次图缩小一半）
        self.pool = nn.MaxPool2d(2, 2)
        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 128)          # 64×7×7 → 128
        self.fc2 = nn.Linear(128, 10)                  # 128 → 10（10个数字）

    def forward(self, x):
        # x: (N, 1, 28, 28)
        x = self.pool(F.relu(self.conv1(x)))   # → (N, 32, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))   # → (N, 64, 7, 7)
        x = torch.flatten(x, 1)                # → (N, 64*7*7)
        x = F.relu(self.fc1(x))                # → (N, 128)
        x = self.fc2(x)                        # → (N, 10)
        return x

# ============================================================
# 4. 初始化模型、损失函数、优化器
# ============================================================
model = MNISTNet().to(DEVICE)
criterion = nn.CrossEntropyLoss()              # 分类任务专用损失
optimizer = optim.Adam(model.parameters(), lr=LR)

print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# 5. 训练函数
# ============================================================
def train_one_epoch(loader):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()                  # 清空梯度
        outputs = model(images)                # 前向传播
        loss = criterion(outputs, labels)      # 算损失
        loss.backward()                        # 反向传播
        optimizer.step()                       # 更新参数

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total

# ============================================================
# 6. 测试函数
# ============================================================
@torch.no_grad()  # 测试时不需要计算梯度（省显存、加速）
def evaluate(loader):
    model.eval()
    correct, total = 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return correct / total

# ============================================================
# 7. 开始训练！
# ============================================================
print("\n开始训练...")
for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(train_loader)
    test_acc = evaluate(test_loader)
    print(f"Epoch {epoch:2d}/{EPOCHS}  |  "
          f"损失: {train_loss:.4f}  |  "
          f"训练准确率: {train_acc:.2%}  |  "
          f"测试准确率: {test_acc:.2%}")

print(f"\n训练完成！最终测试准确率: {evaluate(test_loader):.2%}")

# ============================================================
# 8. 显示一些预测结果
# ============================================================
def show_predictions():
    model.eval()
    images, labels = next(iter(test_loader))
    outputs = model(images.to(DEVICE))
    preds = outputs.argmax(1).cpu()

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i in range(10):
        ax = axes[i // 5, i % 5]
        ax.imshow(images[i].squeeze(), cmap='gray')
        color = 'green' if preds[i] == labels[i] else 'red'
        ax.set_title(f"真实:{labels[i].item()} 预测:{preds[i].item()}", color=color)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

show_predictions()
