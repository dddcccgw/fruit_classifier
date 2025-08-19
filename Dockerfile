# 選擇官方 Python 映像
FROM python:3.10-slim

# 設定工作目錄
WORKDIR /app

# 複製專案檔案到容器內
COPY . /app

# 安裝必要套件
RUN pip install --upgrade pip
RUN pip install torch torchvision matplotlib scikit-learn

# 執行程式
CMD ["python", "fruit_train.py"]
