import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import pandas as pd
from PIL import Image
import os
import numpy as np
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class PastureDataset(Dataset):
    """牧场生物量预测数据集"""
    
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform
        
        self.target_columns = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
        self.image_groups = self._group_by_image()
        
    def _group_by_image(self):
        image_data = {}
        
        for _, row in self.dataframe.iterrows():
            image_path = row['image_path']
            target_name = row['target_name']
            target_value = row['target']
            
            if image_path not in image_data:
                image_data[image_path] = {
                    'Dry_Green_g': 0.0, 'Dry_Dead_g': 0.0, 'Dry_Clover_g': 0.0,
                    'GDM_g': 0.0, 'Dry_Total_g': 0.0
                }
            
            if target_name in image_data[image_path]:
                image_data[image_path][target_name] = target_value
        
        image_list = []
        for img_path, targets in image_data.items():
            image_list.append({
                'image_path': img_path,
                'targets': [targets[col] for col in self.target_columns]
            })
        
        return image_list
    
    def __len__(self):
        return len(self.image_groups)
    
    def __getitem__(self, idx):
        img_info = self.image_groups[idx]
        image_path = img_info['image_path']
        targets = img_info['targets']
        
        full_image_path = os.path.join(self.image_dir, image_path)
        try:
            image = Image.open(full_image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {full_image_path}: {e}")
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        targets_tensor = torch.FloatTensor(targets)
        
        return image, targets_tensor

class BiomassPredictor(nn.Module):
    """基于ResNet-18的生物量预测模型"""
    
    def __init__(self, num_targets=5, pretrained=True):
        super(BiomassPredictor, self).__init__()
        
        self.backbone = models.resnet18(pretrained=pretrained)
        num_features = self.backbone.fc.in_features
        
        self.backbone.fc = nn.Identity()
        
        self.regression_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.1),
            nn.Linear(256, num_targets)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        outputs = self.regression_head(features)
        return outputs

class BiomassTrainer:
    """生物量预测模型训练器"""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.MSELoss()
        self.optimizer = None
        self.scheduler = None
        
        self.train_losses = []
        self.val_losses = []
        
    def setup_optimizer(self, learning_rate=1e-4, weight_decay=1e-4):
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
    
    def train_epoch(self, train_loader):
        self.model.train()
        running_loss = 0.0
        
        for batch_idx, (images, targets) in enumerate(train_loader):
            images, targets = images.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f'Batch {batch_idx}, Loss: {loss.item():.4f}')
        
        epoch_loss = running_loss / len(train_loader)
        self.train_losses.append(epoch_loss)
        
        return epoch_loss
    
    def validate(self, val_loader):
        self.model.eval()
        running_loss = 0.0
        
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(self.device), targets.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                running_loss += loss.item()
        
        epoch_loss = running_loss / len(val_loader)
        self.val_losses.append(epoch_loss)
        
        return epoch_loss
    
    def train(self, train_loader, val_loader, epochs=100, patience=15):
        best_val_loss = float('inf')
        patience_counter = 0
        
        print(f"开始训练，使用设备: {self.device}")
        print(f"训练样本: {len(train_loader.dataset)}, 验证样本: {len(val_loader.dataset)}")
        
        for epoch in range(epochs):
            print(f'Epoch {epoch+1}/{epochs}')
            
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            self.scheduler.step(val_loss)
            
            print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_model.pth')
                print(f'新的最佳模型已保存! Val Loss: {val_loss:.4f}')
            else:
                patience_counter += 1
                print(f'早停计数器: {patience_counter}/{patience}')
            
            if patience_counter >= patience:
                print(f'早停! 在 epoch {epoch+1}')
                break
        
        self.model.load_state_dict(torch.load('best_model.pth'))
        print(f'训练完成! 最佳验证损失: {best_val_loss:.4f}')
        
        return best_val_loss

def get_transforms():
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    return train_transform, val_transform

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    EPOCHS = 100
    PATIENCE = 15
    
    CSV_PATH = r"D:\LIUJIAHUA\task6\data\train.csv"
    IMAGE_DIR = r"D:\LIUJIAHUA\task6\data\train"
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    print("加载数据...")
    df = pd.read_csv(CSV_PATH, delim_whitespace=True)
    print(f"数据形状: {df.shape}")
    
    image_paths = df['image_path'].unique()
    print(f"唯一图像数量: {len(image_paths)}")
    
    train_paths, val_paths = train_test_split(
        image_paths, test_size=0.2, random_state=42, shuffle=True
    )
    
    train_df = df[df['image_path'].isin(train_paths)]
    val_df = df[df['image_path'].isin(val_paths)]
    
    print(f"训练集图像: {len(train_paths)}")
    print(f"验证集图像: {len(val_paths)}")
    
    train_transform, val_transform = get_transforms()
    
    train_dataset = PastureDataset(train_df, IMAGE_DIR, transform=train_transform)
    val_dataset = PastureDataset(val_df, IMAGE_DIR, transform=val_transform)
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True
    )
    
    print("创建模型...")
    model = BiomassPredictor(num_targets=5, pretrained=True)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数数: {total_params:,}")
    print(f"可训练参数数: {trainable_params:,}")
    
    trainer = BiomassTrainer(model, device=device)
    trainer.setup_optimizer(learning_rate=LEARNING_RATE)
    
    best_loss = trainer.train(train_loader, val_loader, epochs=EPOCHS, patience=PATIENCE)

    torch.save(model.state_dict(), 'final_model.pth')
    print("最终模型已保存为 'final_model.pth'")
    
    print("\n模型评估:")
    print(f"最佳验证损失: {best_loss:.4f}")
    
    model.eval()
    val_predictions = []
    val_targets = []
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            outputs = model(images)
            val_predictions.extend(outputs.cpu().numpy())
            val_targets.extend(targets.numpy())
    
    val_predictions = np.array(val_predictions)
    val_targets = np.array(val_targets)
    
    from sklearn.metrics import r2_score
    r2_scores = []
    target_names = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    
    for i in range(5):
        r2 = r2_score(val_targets[:, i], val_predictions[:, i])
        r2_scores.append(r2)
        print(f"{target_names[i]} R² Score: {r2:.4f}")
    
    mean_r2 = np.mean(r2_scores)
    print(f"平均 R² Score: {mean_r2:.4f}")
    
    return model, best_loss, mean_r2

if __name__ == "__main__":
    model, best_loss, mean_r2 = main()
    print("训练完成!")
    print(f"最佳验证损失: {best_loss:.4f}")
    print(f"平均 R² 分数: {mean_r2:.4f}")