import torch
import torch.nn as nn
from torchvision import models

class BiomassPredictor(nn.Module):
    """基于ResNet-18的生物量预测模型"""
    
    def __init__(self, num_targets=5, pretrained=True):
        """
        初始化生物量预测模型
        
        参数:
        - num_targets: 预测目标数量，默认为5个生物量指标
        - pretrained: 是否使用预训练权重
        """
        super(BiomassPredictor, self).__init__()
        
        # 加载预训练的ResNet-18骨干网络
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # 获取特征维度
        num_features = self.backbone.fc.in_features
        
        # 移除原始分类头，保留特征提取器
        self.backbone.fc = nn.Identity()
        
        # 多任务回归头 - 预测5个生物量指标
        self.regression_head = nn.Sequential(
            nn.Dropout(0.3),  # 防止过拟合
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.1),
            nn.Linear(256, num_targets)  # 输出5个预测值
        )
        
        # 初始化回归头的权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        """初始化回归头的权重"""
        for m in self.regression_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
    def forward(self, x):
        """
        前向传播
        
        参数:
        - x: 输入图像张量，形状为 [batch_size, 3, height, width]
        
        返回:
        - outputs: 生物量预测值，形状为 [batch_size, 5]
        """
        # 通过骨干网络提取特征
        features = self.backbone(x)
        
        # 通过回归头得到最终预测
        outputs = self.regression_head(features)
        
        return outputs
    
    def get_feature_dim(self):
        """获取特征维度"""
        return self.backbone.fc.in_features
    
    def freeze_backbone(self):
        """冻结骨干网络参数，只训练回归头"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # 确保回归头参数可训练
        for param in self.regression_head.parameters():
            param.requires_grad = True
    
    def unfreeze_backbone(self):
        """解冻骨干网络参数"""
        for param in self.backbone.parameters():
            param.requires_grad = True

class LightweightBiomassPredictor(nn.Module):
    """轻量级生物量预测模型（基于ResNet-18的简化版本）"""
    
    def __init__(self, num_targets=5, pretrained=True):
        """
        初始化轻量级模型
        
        参数:
        - num_targets: 预测目标数量
        - pretrained: 是否使用预训练权重
        """
        super(LightweightBiomassPredictor, self).__init__()
        
        # 使用较小的骨干网络
        self.backbone = models.resnet18(pretrained=pretrained)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # 简化的回归头
        self.regression_head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(num_features, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_targets)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        return self.regression_head(features)

class MultiTaskBiomassPredictor(nn.Module):
    """多任务生物量预测模型（每个目标有独立的回归头）"""
    
    def __init__(self, num_targets=5, pretrained=True):
        """
        初始化多任务模型
        
        参数:
        - num_targets: 预测目标数量
        - pretrained: 是否使用预训练权重
        """
        super(MultiTaskBiomassPredictor, self).__init__()
        
        self.backbone = models.resnet18(pretrained=pretrained)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # 为每个目标创建独立的回归头
        self.regression_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 1)  # 每个头预测一个目标
            ) for _ in range(num_targets)
        ])
        
    def forward(self, x):
        features = self.backbone(x)
        
        # 每个头独立预测
        outputs = []
        for head in self.regression_heads:
            output = head(features)
            outputs.append(output)
        
        # 拼接所有预测结果
        return torch.cat(outputs, dim=1)

def create_model(model_type='standard', num_targets=5, pretrained=True, device=None):
    """
    创建模型工厂函数
    
    参数:
    - model_type: 模型类型，可选 'standard', 'lightweight', 'multitask'
    - num_targets: 预测目标数量
    - pretrained: 是否使用预训练权重
    - device: 设备（CPU/GPU）
    
    返回:
    - 创建的模型实例
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_type == 'standard':
        model = BiomassPredictor(num_targets=num_targets, pretrained=pretrained)
    elif model_type == 'lightweight':
        model = LightweightBiomassPredictor(num_targets=num_targets, pretrained=pretrained)
    elif model_type == 'multitask':
        model = MultiTaskBiomassPredictor(num_targets=num_targets, pretrained=pretrained)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    return model.to(device)

def load_pretrained_model(model_path, model_type='standard', num_targets=5, device=None):
    """
    加载预训练模型
    
    参数:
    - model_path: 模型权重文件路径
    - model_type: 模型类型
    - num_targets: 预测目标数量
    - device: 设备
    
    返回:
    - 加载权重的模型实例
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建模型
    model = create_model(model_type, num_targets, pretrained=False, device=device)
    
    # 加载权重
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # 如果是包含模型状态的检查点
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # 如果是直接的模型权重
            model.load_state_dict(checkpoint)
        
        print(f"成功加载模型权重: {model_path}")
        
    except Exception as e:
        print(f"加载模型权重失败: {e}")
        print("将使用随机初始化的模型")
    
    model.eval()
    return model

def count_parameters(model):
    """计算模型参数数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'non_trainable_params': total_params - trainable_params
    }

if __name__ == "__main__":
    # 模型测试代码
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 测试标准模型
    print("\n=== 标准模型测试 ===")
    model = BiomassPredictor(num_targets=5, pretrained=True)
    model.to(device)
    
    # 统计参数
    params = count_parameters(model)
    print(f"总参数数: {params['total_params']:,}")
    print(f"可训练参数数: {params['trainable_params']:,}")
    
    # 测试前向传播
    batch_size = 2
    dummy_input = torch.randn(batch_size, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    print(f"预测值范围: [{output.min().item():.4f}, {output.max().item():.4f}]")
    
    # 测试轻量级模型
    print("\n=== 轻量级模型测试 ===")
    lightweight_model = LightweightBiomassPredictor(num_targets=5, pretrained=True)
    lightweight_model.to(device)
    
    lightweight_params = count_parameters(lightweight_model)
    print(f"总参数数: {lightweight_params['total_params']:,}")
    
    # 测试多任务模型
    print("\n=== 多任务模型测试 ===")
    multitask_model = MultiTaskBiomassPredictor(num_targets=5, pretrained=True)
    multitask_model.to(device)
    
    multitask_params = count_parameters(multitask_model)
