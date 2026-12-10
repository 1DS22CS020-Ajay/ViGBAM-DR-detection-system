import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import pandas as pd


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out) * x

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=(kernel_size-1)//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(out)) * x

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.channel_att = ChannelAttention(in_planes, ratio)
        self.spatial_att = SpatialAttention(kernel_size)
    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class VGG16_CBAM(nn.Module):
    def __init__(self, vgg_model, num_classes=5):
        super().__init__()
        self.features = vgg_model.features
        
        self.cbam3 = CBAM(256)
        self.cbam4 = CBAM(512)
        self.cbam5 = CBAM(512)
        
        num_ftrs = vgg_model.classifier[0].in_features
        self.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 16:  
                x = self.cbam3(x)
            elif i == 23:  
                x = self.cbam4(x)
            elif i == 30:  
                x = self.cbam5(x)

        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(ckpt_path="classifier.pt"):
    
    try:
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    except Exception:
        
        vgg = models.vgg16(pretrained=True)
    model = VGG16_CBAM(vgg).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)

    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state = checkpoint['state_dict']
        elif all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            state = checkpoint
        else:
            
            state = None
            for v in checkpoint.values():
                if isinstance(v, dict) and all(isinstance(t, torch.Tensor) for t in v.values()):
                    state = v
                    break
        if state is not None:
            try:
                model.load_state_dict(state, strict=False)
            except Exception:
                
                pass
        else:
            
            pass
        model.eval()
    else:
        
        model = checkpoint.to(device)
        model.eval()

    
    class FeatureExtractor(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.features = model.features
            self.cbam3 = model.cbam3
            self.cbam4 = model.cbam4
            self.cbam5 = model.cbam5

        def forward(self, x):
            for i, layer in enumerate(self.features):
                x = layer(x)
                if i == 16:
                    x = self.cbam3(x)
                elif i == 23:
                    x = self.cbam4(x)
                elif i == 30:
                    x = self.cbam5(x)
            x = torch.flatten(x, 1)
            return x

    feature_extractor = FeatureExtractor(model).to(device)

    return model, feature_extractor


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def extract_features(img_path, feature_extractor):
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception as e:
        print(f"Warning: failed to open {img_path}: {e}")
        return None

    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = feature_extractor(img).detach().cpu().numpy().flatten()
    return feat


def train_rf(img_dir, csv_file, ckpt="classifier.pt"):
    df = pd.read_csv(csv_file)
    _, feature_extractor = load_model(ckpt)

    features, labels = [], []

    for _, row in df.iterrows():
        img_path = os.path.join(img_dir, f"{row['id_code']}.png")
        feat = extract_features(img_path, feature_extractor)
        if feat is None:
            # skip images that couldn't be loaded
            continue
        features.append(feat)
        labels.append(row["diagnosis"])

    features = np.array(features)
    labels = np.array(labels)

    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(features, labels)

    joblib.dump(rf, "rf_classifier.pkl")
    print("Random Forest trained and saved as rf_classifier.pkl")


def predict_stage(img_path, ckpt="classifier.pt"):
    _, feature_extractor = load_model(ckpt)
    feat = extract_features(img_path, feature_extractor).reshape(1, -1)
    rf = joblib.load("rf_classifier.pkl")
    pred = rf.predict(feat)[0]
    return pred


if __name__ == "__main__":
    train_rf(
        img_dir="D:/train_images/train_images", 
        csv_file="D:/train_1.csv",
        ckpt="classifier.pt"
    )
    
    stage = predict_stage("C:/Users/ajays/diabetic-retinopathy-detection-main/e6a5e4718873.png")
    print("Predicted Stage:", stage)





