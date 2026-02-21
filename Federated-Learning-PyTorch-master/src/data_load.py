import copy
import torch
import os
from torchvision import datasets, transforms
import numpy as np
import random
from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal
from sampling import cifar_iid, cifar_noniid

transform_train = transforms.Compose([
    transforms.Resize((64, 64)),  # Imagenette图像较大，调整为64x64
    transforms.RandomCrop(size=64, padding=8),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # Imagenette的标准化参数
])

transform_test = transforms.Compose([
    transforms.Resize((64, 64)),  # 调整测试图像大小
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # Imagenette的标准化参数
])

# 加载Imagenette数据集
data_base_path = '../data/imagenette'
imagenette_path = os.path.join(data_base_path, 'imagenette2')

# 检查数据集是否存在
if not os.path.exists(os.path.join(imagenette_path, 'train')) or not os.path.exists(
        os.path.join(imagenette_path, 'val')):
    print("Imagenette dataset not found. Downloading...")

    # 创建目录
    os.makedirs(data_base_path, exist_ok=True)

    # 下载Imagenette数据集
    import subprocess
    import urllib.request
    import tarfile

    try:
        # 方法1: 使用wget命令（如果可用）
        try:
            subprocess.run([
                'wget',
                'https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz',
                '-P', data_base_path
            ], check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            # 方法2: 使用urllib作为备选
            print("wget not available, using urllib...")
            tgz_url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz"
            tgz_path = os.path.join(data_base_path, "imagenette2.tgz")


            # 显示下载进度
            def download_progress(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                print(f"\rDownloading: {percent}%", end='', flush=True)


            urllib.request.urlretrieve(tgz_url, tgz_path, reporthook=download_progress)
            print("\nDownload completed.")

        # 解压文件
        tgz_path = os.path.join(data_base_path, "imagenette2.tgz")
        print("Extracting...")
        with tarfile.open(tgz_path, 'r:gz') as tar:
            tar.extractall(path=data_base_path)

        # 清理压缩文件
        os.remove(tgz_path)
        print("Imagenette dataset downloaded and extracted successfully.")

    except Exception as e:
        print(f"Error downloading Imagenette: {e}")
        print("Please manually download Imagenette using:")
        print("cd /home/ouyang/gradient_freezing/Code_CIFAR10/data/")
        print("wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz")
        print("tar -xzf imagenette2.tgz")
        raise