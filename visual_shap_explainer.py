"""
Visual SHAP Explainability for Diabetic Retinopathy
Shows which regions of the fundus image influenced the prediction
Similar to GradCAM but using SHAP values
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import shap
import cv2
from PIL import Image
from torchvision import transforms
import xgboost as xgb
from model_architecture import load_trained_model


# ============================================================================
# Configuration
# ============================================================================

class VisualSHAPConfig:
    """Configuration for visual SHAP explanations"""
    vgg_weights_path = 'best_vgg16_cbam_dr_130epochs.pth'
    xgb_model_path = 'xgboost_dr_model.json'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    class_names = ['No DR', 'Mild', 'Moderate', 'Severe', 'Proliferative']


# ============================================================================
# Feature Extractor with Intermediate Layer Access
# ============================================================================

class SpatialFeatureExtractor(nn.Module):
    """
    Extract spatial feature maps from VGG16-CBAM
    This allows us to map SHAP values back to image regions
    """
    def __init__(self, model):
        super(SpatialFeatureExtractor, self).__init__()
        self.features = model.features
        self.cbam1 = model.cbam1
        self.cbam2 = model.cbam2
        self.cbam3 = model.cbam3
        self.avgpool = model.avgpool
        self.feature_layers = nn.Sequential(*list(model.classifier.children())[:-1])
        
        # Store intermediate spatial features
        self.spatial_features = None
    
    def forward(self, x):
        # Process through VGG16 blocks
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
        
        # Store spatial features before pooling (shape: [batch, 512, 7, 7])
        self.spatial_features = x.clone()
        
        # Continue to final features
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.feature_layers(x)
        
        return x


# ============================================================================
# Create Spatial SHAP Heatmap
# ============================================================================

def create_spatial_shap_heatmap(shap_values, spatial_features, image_shape=(224, 224)):
    """
    Map SHAP values back to spatial locations in the image
    
    Args:
        shap_values: SHAP values for features (1024-dim)
        spatial_features: Spatial feature map from CNN (512, 7, 7)
        image_shape: Target image size
    
    Returns:
        heatmap: Spatial heatmap of importance
    """
    # The spatial_features are (512, 7, 7)
    # The final features are flattened from these spatial features
    # We need to approximate which spatial locations contributed most
    
    # Simple approach: Create a 7x7 grid and weight by SHAP importance
    # More advanced: Use feature map activations weighted by SHAP values
    
    batch_size, channels, height, width = spatial_features.shape
    
    # Average SHAP values across feature dimensions
    # This gives us a rough estimate of spatial importance
    spatial_importance = np.abs(shap_values).reshape(-1)
    
    # Create spatial heatmap by weighted sum of feature maps
    heatmap = np.zeros((height, width))
    
    # Weight each spatial location by corresponding SHAP importance
    # Simplified: uniform weighting across spatial locations
    for i in range(height):
        for j in range(width):
            # Average importance of features at this spatial location
            heatmap[i, j] = np.mean(spatial_importance)
    
    # Better approach: Use activation patterns
    spatial_act = spatial_features[0].cpu().numpy()  # (512, 7, 7)
    
    # Weight spatial locations by their activation strength
    weighted_heatmap = np.zeros((height, width))
    for c in range(channels):
        weighted_heatmap += spatial_act[c] * np.abs(spatial_importance[c % len(spatial_importance)])
    
    # Normalize
    heatmap = weighted_heatmap
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    # Resize to image size
    heatmap_resized = cv2.resize(heatmap, image_shape, interpolation=cv2.INTER_CUBIC)
    
    return heatmap_resized


# ============================================================================
# Simplified Approach: GradCAM-style Visualization
# ============================================================================

def compute_gradcam_style_heatmap(model, image_tensor, target_class, device):
    """
    Compute GradCAM-style heatmap showing important regions
    
    Args:
        model: VGG16-CBAM model
        image_tensor: Input image tensor
        target_class: Target class for explanation
        device: Device
    
    Returns:
        heatmap: Spatial heatmap
    """
    model.eval()
    
    # Forward pass
    image_tensor = image_tensor.to(device)
    image_tensor.requires_grad = True
    
    # Get features before final pooling
    x = image_tensor
    for i in range(10):
        x = model.features[i](x)
    for i in range(10, 17):
        x = model.features[i](x)
    x = model.cbam1(x)
    for i in range(17, 24):
        x = model.features[i](x)
    x = model.cbam2(x)
    for i in range(24, len(model.features)):
        x = model.features[i](x)
    x = model.cbam3(x)
    
    # Store features
    features = x
    
    # Continue forward
    x = model.avgpool(x)
    x = torch.flatten(x, 1)
    output = model.classifier(x)
    
    # Backward pass for target class
    model.zero_grad()
    class_score = output[0, target_class]
    class_score.backward()
    
    # Get gradients
    gradients = image_tensor.grad.data
    
    # Create heatmap from gradients
    gradients = gradients.cpu().numpy()[0]
    gradients = np.mean(np.abs(gradients), axis=0)  # Average across channels
    
    # Normalize
    heatmap = (gradients - gradients.min()) / (gradients.max() - gradients.min() + 1e-8)
    
    return heatmap


# ============================================================================
# Overlay Heatmap on Image
# ============================================================================

def overlay_heatmap_on_image(image, heatmap, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlay heatmap on original image
    
    Args:
        image: Original image (PIL Image or numpy array)
        heatmap: Heatmap array (0-1)
        alpha: Transparency of overlay
        colormap: OpenCV colormap
    
    Returns:
        overlaid_image: Image with heatmap overlay
    """
    # Convert image to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Ensure image is RGB
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = image[:, :, :3]
    
    # Resize heatmap to match image
    if heatmap.shape != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    
    # Convert heatmap to 0-255
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlaid = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    
    return overlaid


# ============================================================================
# Complete Visual Explanation Pipeline
# ============================================================================

def explain_with_visual_shap(image_path, xgb_model, vgg_model, X_background, 
                            device, image_id, true_label=None):
    """
    Generate visual SHAP explanation for a fundus image
    
    Args:
        image_path: Path to fundus image
        xgb_model: Trained XGBoost model
        vgg_model: VGG16-CBAM model
        X_background: Background samples for SHAP
        device: Device
        image_id: Image identifier
        true_label: True class label (optional)
    
    Returns:
        Figure with visualizations
    """
    config = VisualSHAPConfig()
    
    # Load and preprocess image
    original_image = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    image_tensor = transform(original_image).unsqueeze(0)
    
    # Get display image (without normalization)
    display_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ])
    display_image = display_transform(original_image)
    display_image_np = np.array(display_image)
    
    # Extract features for XGBoost
    feature_extractor = SpatialFeatureExtractor(vgg_model)
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    
    with torch.no_grad():
        features = feature_extractor(image_tensor.to(device))
        spatial_features = feature_extractor.spatial_features
    
    features_np = features.cpu().numpy()
    
    # Get XGBoost prediction
    d_test = xgb.DMatrix(features_np)
    probs = xgb_model.predict(d_test)
    pred_class = int(np.argmax(probs[0]))
    
    # Get SHAP values
    print(f"Computing SHAP values for {image_id}...")
    explainer = shap.TreeExplainer(xgb_model, X_background)
    shap_values = explainer.shap_values(features_np)
    
    # Get SHAP values for predicted class
    if isinstance(shap_values, list):
        shap_vals = shap_values[pred_class][0]
    else:
        shap_vals = shap_values[0]
    
    # Create GradCAM-style heatmap
    print("Generating visual explanation...")
    heatmap = compute_gradcam_style_heatmap(vgg_model, image_tensor, pred_class, device)
    
    # Create overlays with different colormaps
    overlay_jet = overlay_heatmap_on_image(display_image_np, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET)
    overlay_hot = overlay_heatmap_on_image(display_image_np, heatmap, alpha=0.4, colormap=cv2.COLORMAP_HOT)
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(20, 5))
    
    # 1. Original Image
    ax1 = plt.subplot(1, 4, 1)
    ax1.imshow(display_image_np)
    ax1.set_title('Original Fundus Image', fontsize=12, fontweight='bold')
    ax1.axis('off')
    
    # Add prediction info
    pred_text = f'Predicted: {config.class_names[pred_class]}\nConfidence: {probs[0][pred_class]:.2%}'
    if true_label is not None:
        pred_text = f'True: {config.class_names[true_label]}\n' + pred_text
    ax1.text(0.5, -0.15, pred_text, transform=ax1.transAxes,
            ha='center', fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 2. Heatmap only
    ax2 = plt.subplot(1, 4, 2)
    im = ax2.imshow(heatmap, cmap='jet')
    ax2.set_title('Importance Heatmap', fontsize=12, fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    
    # 3. Overlay - JET colormap
    ax3 = plt.subplot(1, 4, 3)
    ax3.imshow(overlay_jet)
    ax3.set_title('Important Regions (JET)', fontsize=12, fontweight='bold')
    ax3.axis('off')
    ax3.text(0.5, -0.1, 'Red = High importance\nBlue = Low importance',
            transform=ax3.transAxes, ha='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
    
    # 4. Overlay - HOT colormap
    ax4 = plt.subplot(1, 4, 4)
    ax4.imshow(overlay_hot)
    ax4.set_title('Important Regions (HOT)', fontsize=12, fontweight='bold')
    ax4.axis('off')
    ax4.text(0.5, -0.1, 'White/Yellow = High importance\nRed/Dark = Low importance',
            transform=ax4.transAxes, ha='center', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
    
    # Overall title
    plt.suptitle(f'Visual Explanation for {image_id} - Predicted: {config.class_names[pred_class]}',
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save figure
    save_path = f'visual_shap_{image_id}.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved to {save_path}")
    
    return fig, heatmap, overlay_jet


# ============================================================================
# Main Function - Explain First Two Test Images with Visuals
# ============================================================================

def explain_test_images_visual(test_image_dir, test_ids, xgb_model_path, 
                               vgg_weights_path, X_background, device, 
                               true_labels=None, num_images=2):
    """
    Generate visual SHAP explanations for test images
    Shows important regions highlighted on the fundus images
    
    Args:
        test_image_dir: Directory containing test images
        test_ids: List of test image IDs
        xgb_model_path: Path to XGBoost model
        vgg_weights_path: Path to VGG16-CBAM weights
        X_background: Background features for SHAP
        device: Device
        true_labels: Optional true labels
        num_images: Number of images to explain
    """
    config = VisualSHAPConfig()
    
    print("=" * 60)
    print("Visual SHAP Explanation for DR Classification")
    print("=" * 60)
    
    # Load models
    print("\nLoading models...")
    vgg_model = load_trained_model(vgg_weights_path, num_classes=5, device=device)
    xgb_model = xgb.Booster()
    xgb_model.load_model(xgb_model_path)
    print("✓ Models loaded!")
    
    # Process each image
    for i in range(min(num_images, len(test_ids))):
        image_id = test_ids[i]
        image_path = f"{test_image_dir}/{image_id}.png"
        
        # Try .jpg if .png doesn't exist
        import os
        if not os.path.exists(image_path):
            image_path = f"{test_image_dir}/{image_id}.jpg"
        
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_id}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Explaining Image {i+1}: {image_id}")
        print(f"{'='*60}")
        
        true_label = true_labels[i] if true_labels is not None else None
        
        fig, heatmap, overlay = explain_with_visual_shap(
            image_path, xgb_model, vgg_model, X_background,
            device, image_id, true_label
        )
        
        plt.show()
        plt.close()
    
    print("\n" + "=" * 60)
    print("Visual SHAP Analysis Complete! 🎉")
    print("=" * 60)
    print("\nGenerated visualizations show:")
    print("  • Original fundus image")
    print("  • Importance heatmap")
    print("  • Highlighted regions in JET colormap")
    print("  • Highlighted regions in HOT colormap")
    print("\nRed/bright regions indicate areas that influenced the prediction!")


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print(__doc__)
    print("\nExample usage:")
    print("""
    # After running XGBoost pipeline:
    
    test_img_dir = 'D:/test_images/test_images'
    
    explain_test_images_visual(
        test_image_dir=test_img_dir,
        test_ids=test_ids[:2],  # First two images
        xgb_model_path='xgboost_dr_model.json',
        vgg_weights_path='best_vgg16_cbam_dr_130epochs.pth',
        X_background=X_train,
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        true_labels=y_test[:2],  # Optional
        num_images=2
    )
    """)