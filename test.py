import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import pandas as pd
import numpy as np
from PIL import Image
import os
import argparse

# 导入训练代码中的类
from modelf.m_resnet import BiomassPredictor, PastureDataset, get_transforms

def load_model(model_path, num_targets=5, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """加载训练好的模型"""
    model = BiomassPredictor(num_targets=num_targets, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_single_image(model, image_path, transform, device):
    """对单张图像进行预测"""
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None
    
    # 应用变换
    if transform:
        image = transform(image)
    
    # 添加批次维度
    image = image.unsqueeze(0).to(device)
    
    with torch.no_grad():
        prediction = model(image)
    
    return prediction.cpu().numpy()[0]

def evaluate_model(model, test_loader, device):
    """在测试集上评估模型"""
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            outputs = model(images)
            
            all_predictions.extend(outputs.cpu().numpy())
            all_targets.extend(targets.numpy())
    
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    
    return all_predictions, all_targets

def calculate_metrics(predictions, targets):
    """计算评估指标"""
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    
    target_names = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    metrics = {}
    
    for i in range(5):
        pred = predictions[:, i]
        true = targets[:, i]
        
        metrics[target_names[i]] = {
            'R2': r2_score(true, pred),
            'MSE': mean_squared_error(true, pred),
            'RMSE': np.sqrt(mean_squared_error(true, pred)),
            'MAE': mean_absolute_error(true, pred)
        }
    
    return metrics

def main():
    """主测试函数"""
    parser = argparse.ArgumentParser(description='生物量预测模型测试')
    parser.add_argument('--model_path', type=str, required=True, help='模型权重文件路径')
    parser.add_argument('--test_csv', type=str, required=True, help='测试集CSV文件路径')
    parser.add_argument('--image_dir', type=str, required=True, help='图像目录路径')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    
    args = parser.parse_args()
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 检查文件是否存在
    if not os.path.exists(args.model_path):
        print(f"错误: 模型文件 {args.model_path} 不存在")
        return
    
    if not os.path.exists(args.test_csv):
        print(f"错误: 测试CSV文件 {args.test_csv} 不存在")
        return
    
    # 加载模型
    print("加载模型...")
    try:
        model = load_model(args.model_path, device=device)
        print("模型加载成功!")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return
    
    # 加载测试数据
    print("加载测试数据...")
    try:
        test_df = pd.read_csv(args.test_csv, delim_whitespace=True)
        print(f"测试数据形状: {test_df.shape}")
    except Exception as e:
        print(f"数据加载失败: {e}")
        return
    
    # 获取数据变换（使用验证集变换）
    _, test_transform = get_transforms()
    
    # 创建测试数据集
    test_dataset = PastureDataset(test_df, args.image_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )
    
    print(f"测试样本数量: {len(test_dataset)}")
    
    # 评估模型
    print("\n开始模型评估...")
    predictions, targets = evaluate_model(model, test_loader, device)
    
    # 计算指标
    metrics = calculate_metrics(predictions, targets)
    
    # 打印结果
    print("\n" + "="*80)
    print("模型评估结果")
    print("="*80)
    
    target_names = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    
    for target_name in target_names:
        if target_name in metrics:
            m = metrics[target_name]
            print(f"\n{target_name}:")
            print(f"  R² Score: {m['R2']:.4f}")
            print(f"  MSE:      {m['MSE']:.4f}")
            print(f"  RMSE:     {m['RMSE']:.4f}")
            print(f"  MAE:      {m['MAE']:.4f}")
    
    # 计算平均指标
    avg_r2 = np.mean([metrics[name]['R2'] for name in target_names])
    avg_rmse = np.mean([metrics[name]['RMSE'] for name in target_names])
    avg_mae = np.mean([metrics[name]['MAE'] for name in target_names])
    
    print(f"\n平均指标:")
    print(f"平均 R²:  {avg_r2:.4f}")
    print(f"平均 RMSE: {avg_rmse:.4f}")
    print(f"平均 MAE:  {avg_mae:.4f}")
    
    # 单张图像预测示例
    if len(test_dataset) > 0:
        print(f"\n单张图像预测示例:")
        sample_image_path = os.path.join(args.image_dir, test_dataset.image_groups[0]['image_path'])
        
        if os.path.exists(sample_image_path):
            prediction = predict_single_image(model, sample_image_path, test_transform, device)
            if prediction is not None:
                print(f"图像: {test_dataset.image_groups[0]['image_path']}")
                for i, target_name in enumerate(target_names):
                    print(f"  {target_name}: {prediction[i]:.4f}")
        
        # 保存预测结果
        results_df = pd.DataFrame(predictions, columns=target_names)
        results_df['image_path'] = [item['image_path'] for item in test_dataset.image_groups]
        
        # 添加真实值（如果可用）
        for i, target_name in enumerate(target_names):
            results_df[f'true_{target_name}'] = targets[:, i]
        
        results_df.to_csv('test_predictions.csv', index=False)
        print(f"\n预测结果已保存到: test_predictions.csv")

if __name__ == "__main__":
    main()