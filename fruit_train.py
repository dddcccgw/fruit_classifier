import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 設定圖片轉換
transform = transforms.Compose([
    transforms.Resize((64, 64)),  # 調整圖片大小
    transforms.ToTensor()          # 轉成張量 Tensor
])

# 載入資料集
train_data = datasets.ImageFolder('fruits_small', transform=transform)

# 把資料切成小批次，方便訓練
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

# 看看資料長什麼樣
print("類別名稱：", train_data.classes)
print("資料數量：", len(train_data))


######建立神經網路模型

import torch.nn as nn
import torch.nn.functional as F

# 定義模型
class FruitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64*64*3, 128)  # 第一層，輸入 64x64x3，輸出 128
        self.fc2 = nn.Linear(128, 64)       # 第二層，輸出 64
        self.fc3 = nn.Linear(64, len(train_data.classes))  # 最後輸出類別數量

    def forward(self, x):
        x = x.view(-1, 64*64*3)  # 攤平成一維向量
        x = F.relu(self.fc1(x))  # 激活函數 ReLU
        x = F.relu(self.fc2(x))
        x = self.fc3(x)          # 最後一層不加激活，交給 loss function
        return x

# 建立模型實例
model = FruitNet()
print(model)


#####訓練模型
# 選擇優化器和損失函數
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()  # 多類別分類常用的損失函數

# 訓練迴圈
num_epochs = 30
for epoch in range(num_epochs):
    model.train()  # 訓練模式
    total_loss = 0
    for images, labels in train_loader:
        optimizer.zero_grad()          # 清空梯度
        outputs = model(images)        # 前向傳播
        loss = criterion(outputs, labels)  # 計算 loss
        loss.backward()                # 反向傳播
        optimizer.step()               # 更新權重
        total_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss/len(train_loader):.4f}")

# 驗證模型
model.eval()  # 驗證模式，不更新權重
correct = 0
total = 0

with torch.no_grad():  # 驗證不需要計算梯度
    for images, labels in train_loader:  # 這裡用 train_loader 或 val_loader
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)  # 取最大值對應的類別
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = correct / total * 100
print(f"訓練資料準確率: {accuracy:.2f}%")


# 儲存模型
##torch.save(model.state_dict(), 'fruit_model.pth')