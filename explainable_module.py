import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from torchvision import transforms
import xgboost as xgb
from model_architecture import load_trained_model


# ============================================================================
# Configuration
# ============================================================================

class Config:
    vgg_weights_path = 'best_vgg16_cbam_dr_130epochs.pth'
    xgb_model_path = 'xgboost_dr_model.json'
    test_img_dir = 'D:/test_images/test_images'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    class_names = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']


# ============================================================================
# GradCAM Implementation (Better than DeepExplainer for CNNs)
# ============================================================================

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping
    Shows which regions of the image are important for prediction
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """
        Generate class activation map
        
        Args:
            input_tensor: Input image tensor
            target_class: Target class (if None, use predicted class)
        
        Returns:
            cam: Class activation map
            prediction: Predicted class
        """
        # Forward pass
        self.model.eval()
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        # Generate CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        device = input_tensor.device
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=device)
        for i, w in enumerate(weights):
            cam += w.to(device) * activations[i].to(device)
        
        # Apply ReLU
        cam = torch.relu(cam)
        
        # Normalize
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, target_class, output[0].softmax(0).detach().cpu().numpy()


# ============================================================================
# Feature Extractor for XGBoost
# ============================================================================

class FeatureExtractor(nn.Module):
    """Extract 1024-dim features for XGBoost"""
    def __init__(self, model):
        super(FeatureExtractor, self).__init__()
        self.features = model.features
        self.cbam1 = model.cbam1
        self.cbam2 = model.cbam2
        self.cbam3 = model.cbam3
        self.avgpool = model.avgpool
        self.feature_layers = nn.Sequential(*list(model.classifier.children())[:-1])
    
    def forward(self, x):
        for i in range(10):
            x = self.features[i](x)
        for i in range(10, 17):
            x = self.features[i](x)
        x = self.cbam1(x)
        for i in range(17, 24):
            x = self.features[i](x)
        x = self.cbam2(x)
        for i in range(24, len(self.features)):
            x = self.features[i](x)
        x = self.cbam3(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.feature_layers(x)
        return x


# ============================================================================
# Visualization Functions
# ============================================================================

def overlay_heatmap(image, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """Overlay heatmap on image"""
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Resize heatmap to match image
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Convert to colormap
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlaid = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return overlaid


def create_explanation_figure(original_image, heatmap, prediction, probabilities, 
                              true_label, class_names, image_id):
    """Create comprehensive explanation figure"""
    fig = plt.figure(figsize=(20, 5))
    
    # 1. Original Image
    ax1 = plt.subplot(1, 4, 1)
    ax1.imshow(original_image)
    ax1.set_title('Original Fundus Image', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    pred_text = f'Predicted: {class_names[prediction]}\n'
    if true_label is not None:
        pred_text = f'True: {class_names[true_label]}\n' + pred_text
    pred_text += f'Confidence: {probabilities[prediction]:.1%}'
    
    ax1.text(0.5, -0.15, pred_text, transform=ax1.transAxes,
            ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 2. Heatmap
    ax2 = plt.subplot(1, 4, 2)
    im = ax2.imshow(heatmap, cmap='jet')
    ax2.set_title('Importance Heatmap', fontsize=12, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    
    # 3. JET Overlay
    overlay_jet = overlay_heatmap(original_image, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET)
    ax3 = plt.subplot(1, 4, 3)
    ax3.imshow(overlay_jet)
    ax3.set_title('Important Regions (JET)', fontsize=12, fontweight='bold')
    ax3.axis('off')
    ax3.text(0.5, -0.1, 'Red/Pink = High importance\nBlue = Low importance',
            transform=ax3.transAxes, ha='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
    
    # 4. HOT Overlay
    overlay_hot = overlay_heatmap(original_image, heatmap, alpha=0.4, colormap=cv2.COLORMAP_HOT)
    ax4 = plt.subplot(1, 4, 4)
    ax4.imshow(overlay_hot)
    ax4.set_title('Important Regions (HOT)', fontsize=12, fontweight='bold')
    ax4.axis('off')
    ax4.text(0.5, -0.1, 'White/Yellow = High\nRed/Dark = Low',
            transform=ax4.transAxes, ha='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
    
    plt.suptitle(f'Visual Explanation - {image_id} | Predicted: {class_names[prediction]}',
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    return fig


# ============================================================================
# Main Explanation Pipeline
# ============================================================================

def explain_image(image_path, vgg_model, xgb_model, config, image_id, true_label=None):
    """
    Generate visual explanation for a single image
    
    Args:
        image_path: Path to image
        vgg_model: VGG16-CBAM model
        xgb_model: XGBoost model
        config: Configuration
        image_id: Image identifier
        true_label: True label (optional)
    
    Returns:
        figure: Matplotlib figure with explanations
    """
    # Load image
    original_image = Image.open(image_path).convert('RGB')
    
    # Prepare for display
    display_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ])
    display_image = display_transform(original_image)
    display_image_np = np.array(display_image)
    
    # Prepare for model
    model_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image_tensor = model_transform(original_image).unsqueeze(0).to(config.device)
    
    # Extract features for XGBoost
    feature_extractor = FeatureExtractor(vgg_model).to(config.device)
    feature_extractor.eval()
    
    with torch.no_grad():
        features = feature_extractor(image_tensor)
    
    # Get XGBoost prediction
    d_test = xgb.DMatrix(features.cpu().numpy())
    probs = xgb_model.predict(d_test)[0]
    xgb_prediction = int(np.argmax(probs))
    
    # Generate GradCAM
    print(f"Generating GradCAM for {image_id}...")
    
    # Use the last CBAM layer as target
    gradcam = GradCAM(vgg_model, vgg_model.cbam3)
    
    cam, vgg_prediction, vgg_probs = gradcam.generate_cam(image_tensor, target_class=xgb_prediction)
    
    # Create visualization
    fig = create_explanation_figure(
        display_image_np, cam, xgb_prediction, probs,
        true_label, config.class_names, image_id
    )
    
    # Save
    save_path = f'visual_explanation_{image_id}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved to {save_path}")
    
    # Print detailed info
    print(f"\nPredicted: {config.class_names[xgb_prediction]} (Class {xgb_prediction})")
    if true_label is not None:
        print(f"True Label: {config.class_names[true_label]} (Class {true_label})")
    print(f"\nClass Probabilities:")
    for i, (cls_name, prob) in enumerate(zip(config.class_names, probs)):
        marker = "★" if i == xgb_prediction else " "
        print(f"  {marker} {cls_name:15s}: {prob:.4f} ({prob*100:.1f}%)")
    
    return fig


# ============================================================================
# Main Function
# ============================================================================

def main():
    """Main function"""
    config = Config()
    
    print("=" * 60)
    print("Visual Explanation for DR Classification")
    print("=" * 60)
    print(f"Device: {config.device}")
    
    # Load models
    print("\nLoading models...")
    vgg_model = load_trained_model(config.vgg_weights_path, num_classes=5, device=config.device)
    
    xgb_model = xgb.Booster()
    xgb_model.load_model(config.xgb_model_path)
    print("✓ Models loaded!")
    
    # Get test image IDs
    import pandas as pd
    test_df = pd.read_csv('D:/test.csv')
    test_ids = test_df['id_code'].tolist()
    
    # Get true labels if available
    if 'diagnosis' in test_df.columns:
        true_labels = test_df['diagnosis'].tolist()
    else:
        true_labels = [None] * len(test_ids)
    
    # Explain first 2 images
    num_images = 2
    
    for i in range(num_images):
        image_id = test_ids[i]
        image_path = f"{config.test_img_dir}/{image_id}.png"
        
        # Try .jpg if .png doesn't exist
        import os
        if not os.path.exists(image_path):
            image_path = f"{config.test_img_dir}/{image_id}.jpg"
        
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_id}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Explaining Image {i+1}/{num_images}: {image_id}")
        print(f"{'='*60}")
        
        fig = explain_image(
            image_path, vgg_model, xgb_model, config,
            image_id, true_labels[i]
        )
        
        plt.show()
        plt.close()
    
    print("\n" + "=" * 60)
    print("Explanation Complete! 🎉")
    print("=" * 60)
    print(f"\nGenerated {num_images} visual explanations")
    print("Check the saved PNG files for detailed visualizations")


if __name__ == "__main__":
    main()