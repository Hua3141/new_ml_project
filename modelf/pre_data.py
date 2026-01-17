from torchvision import transforms
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from PIL import Image
import os

def get_image_transforms(image_size=224):
    """
    获取图像预处理转换函数
    
    参数:
    - image_size: 目标图像尺寸
    
    返回:
    - train_transform: 训练集转换（包含数据增强）
    - val_transform: 验证集/测试集转换
    """
    # ImageNet标准化参数
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # 训练集转换（包含数据增强）
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # 验证集/测试集转换
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    return train_transform, val_transform


def get_image_transforms(image_size=224):
    """
    获取图像预处理转换函数
    
    参数:
    - image_size: 目标图像尺寸
    
    返回:
    - train_transform: 训练集转换（包含数据增强）
    - val_transform: 验证集/测试集转换
    """
    # ImageNet标准化参数
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # 训练集转换（包含数据增强）
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # 验证集/测试集转换
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    return train_transform, val_transform




def split_dataset(csv_path, test_size=0.2, val_size=0.2, random_state=42):
    """
    划分数据集为训练集、验证集和测试集
    
    参数:
    - csv_path: CSV文件路径
    - test_size: 测试集比例
    - val_size: 验证集比例（占训练集剩余部分）
    - random_state: 随机种子
    
    返回:
    - train_df, val_df, test_df: 划分后的数据框
    """
    # 读取CSV文件
    df = pd.read_csv(csv_path)
    
    # 提取唯一的图像ID（去除后缀）
    df['image_id'] = df['image_path'].str.extract(r'(ID\d+)')[0]
    unique_images = df['image_id'].unique()
    
    # 第一次划分：分离测试集
    train_val_ids, test_ids = train_test_split(
        unique_images, 
        test_size=test_size, 
        random_state=random_state
    )
    
    # 第二次划分：训练集和验证集
    train_ids, val_ids = train_test_split(
        train_val_ids, 
        test_size=val_size, 
        random_state=random_state
    )
    
    # 根据图像ID筛选数据
    train_df = df[df['image_id'].isin(train_ids)]
    val_df = df[df['image_id'].isin(val_ids)]
    test_df = df[df['image_id'].isin(test_ids)]
    
    print(f"训练集: {len(train_ids)} 张图像, {len(train_df)} 条记录")
    print(f"验证集: {len(val_ids)} 张图像, {len(val_df)} 条记录")
    print(f"测试集: {len(test_ids)} 张图像, {len(test_df)} 条记录")
    
    return train_df, val_df, test_df

def complete_preprocessing_pipeline(csv_path, image_dir, batch_size=32):
    """
    完整的预处理流程
    
    参数:
    - csv_path: CSV文件路径
    - image_dir: 图像目录路径
    - batch_size: 批次大小
    
    返回:
    - train_loader, val_loader, test_loader: 数据加载器
    - target_columns: 目标变量列名
    """
    
    # 1. 划分数据集
    print("步骤1: 划分数据集...")
    train_df, val_df, test_df = split_dataset(csv_path)
    
    # 2. 加载生物量数据
    print("步骤2: 加载生物量数据...")
    train_targets, target_columns = load_biomass_data(train_df)
    val_targets, _ = load_biomass_data(val_df)
    test_targets, _ = load_biomass_data(test_df)
    
    # 3. 获取图像转换函数
    print("步骤3: 准备图像转换...")
    train_transform, val_transform = get_image_transforms()
    
    # 4. 创建数据集
    print("步骤4: 创建数据集...")
    train_dataset = PastureDataset(train_df, train_targets, train_transform, image_dir)
    val_dataset = PastureDataset(val_df, val_targets, val_transform, image_dir)
    test_dataset = PastureDataset(test_df, test_targets, val_transform, image_dir)
    
    # 5. 创建数据加载器
    print("步骤5: 创建数据加载器...")
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    
    print("预处理完成!")
    print(f"目标变量: {target_columns}")
    
    return train_loader, val_loader, test_loader, target_columns