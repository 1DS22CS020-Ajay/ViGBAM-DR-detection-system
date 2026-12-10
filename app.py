from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np
import cv2
import xgboost as xgb
from model_architecture import load_trained_model
from XGBclassifier import FeatureExtractor as XGBFeatureExtractor, Config as XGBConfig

app = Flask(__name__)
app.config['UPLOAD_FOLDER']       = 'uploads'
app.config['HEATMAP_FOLDER']      = 'static/heatmaps'
app.config['MAX_CONTENT_LENGTH']  = 16 * 1024 * 1024
app.config['ALLOWED_EXTENSIONS']  = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

os.makedirs(app.config['UPLOAD_FOLDER'],  exist_ok=True)
os.makedirs(app.config['HEATMAP_FOLDER'], exist_ok=True)

DR_STAGES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "PDR"
}

# ─────────────────────────────────────────────────────────────────────────────
# Model architecture (same as training)
# ─────────────────────────────────────────────────────────────────────────────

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
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x))) * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1))) * x


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.channel_att = ChannelAttention(in_planes, ratio)
        self.spatial_att = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial_att(self.channel_att(x))


class VGG16_CBAM(nn.Module):
    def __init__(self, vgg_model, num_classes=5):
        super().__init__()
        self.features  = vgg_model.features
        self.cbam3     = CBAM(256)
        self.cbam4     = CBAM(512)
        self.cbam5     = CBAM(512)
        num_ftrs       = vgg_model.classifier[0].in_features
        self.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, 512),      nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        for i, layer in enumerate(self.features):
            x = layer(x)
            if   i == 16: x = self.cbam3(x)
            elif i == 23: x = self.cbam4(x)
            elif i == 30: x = self.cbam5(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class FeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = model.features
        self.cbam3    = model.cbam3
        self.cbam4    = model.cbam4
        self.cbam5    = model.cbam5

    def forward(self, x):
        for i, layer in enumerate(self.features):
            x = layer(x)
            if   i == 16: x = self.cbam3(x)
            elif i == 23: x = self.cbam4(x)
            elif i == 30: x = self.cbam5(x)
        return torch.flatten(x, 1)


# ─────────────────────────────────────────────────────────────────────────────
# GradCAM helper
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """Generates GradCAM heatmap on the final conv block of the VGG16_CBAM model."""

    def __init__(self, model: VGG16_CBAM):
        self.model     = model
        self.fmap      = None
        self.grad      = None
        self._handles  = []
        # Hook on the last conv layer (index 30 in features)
        self._handles.append(
            model.features[30].register_forward_hook(self._save_fmap)
        )
        self._handles.append(
            model.features[30].register_full_backward_hook(self._save_grad)
        )

    def _save_fmap(self, module, inp, out):
        self.fmap = out

    def _save_grad(self, module, gin, gout):
        self.grad = gout[0]

    def generate(self, inp_tensor, class_idx=None):
        """
        inp_tensor : (1, 3, 224, 224) on device
        Returns    : numpy uint8 heatmap (H, W, 3) BGR, same size as input
        """
        self.model.eval()
        inp = inp_tensor.requires_grad_(True)
        logits = self.model(inp)

        if class_idx is None:
            class_idx = int(logits.argmax(1).item())

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.grad[0].mean(dim=(1, 2))          # (C,)
        cam     = (weights[:, None, None] * self.fmap[0]).sum(0)  # (H, W)
        cam     = F.relu(cam).detach().cpu().numpy()
        cam    -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        cam_u8  = (cam * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(cv2.resize(cam_u8, (224, 224)), cv2.COLORMAP_JET)
        return heatmap, class_idx

    def remove(self):
        for h in self._handles:
            h.remove()


# ─────────────────────────────────────────────────────────────────────────────
# Transform
# ─────────────────────────────────────────────────────────────────────────────

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
])

# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

device          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vgg_cbam_model  = None
feature_extractor = None
xgb_model       = None
gradcam          = None


def load_models():
    global vgg_cbam_model, feature_extractor, xgb_model, gradcam

    try:
        cfg          = XGBConfig()
        weights_path = getattr(cfg, "weights_path", "best_vgg16_cbam_dr_130epochs.pth")
        num_classes  = getattr(cfg, "num_classes", 5)
    except Exception:
        weights_path = "best_vgg16_cbam_dr_130epochs.pth"
        num_classes  = 5

    # Load VGG16+CBAM
    try:
        model             = load_trained_model(weights_path=weights_path,
                                               num_classes=num_classes, device=device)
        vgg_cbam_model    = model.to(device)
        feature_extractor = XGBFeatureExtractor(model).to(device)
        feature_extractor.eval()
        # GradCAM uses the full VGG16_CBAM model
        gradcam = GradCAM(vgg_cbam_model)
        print(f"VGG16+CBAM loaded from {weights_path}.")
    except Exception as e:
        print(f"Error loading VGG16+CBAM: {e}")
        vgg_cbam_model = feature_extractor = gradcam = None

    # Load XGBoost
    xgb_path = "xgboost_dr_model.json"
    if os.path.exists(xgb_path):
        try:
            xgb_model = xgb.Booster()
            xgb_model.load_model(xgb_path)
            print("XGBoost classifier loaded.")
        except Exception as e:
            print(f"Error loading XGBoost: {e}")
            xgb_model = None
    else:
        print(f"Warning: {xgb_path} not found.")
        xgb_model = None


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def extract_features(img_path):
    """Extract XGBoost features via FeatureExtractor (no_grad is fine here)."""
    if feature_extractor is None:
        raise ValueError("Feature extractor not loaded")
    img = Image.open(img_path).convert("RGB")
    inp = TRANSFORM(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = feature_extractor(inp).detach().cpu().numpy().flatten()
    # Return inp without grad — GradCAM will build its own fresh tensor
    return feat, inp


def generate_heatmap(orig_img_path, filename_stem, predicted_class):
    """
    Run a fresh forward+backward pass through vgg_cbam_model to get GradCAM.
    Uses its own tensor with requires_grad=True — completely independent of
    the XGBoost feature extraction pass.
    """
    if gradcam is None or vgg_cbam_model is None:
        return None
    try:
        # Fresh tensor with gradient tracking
        img      = Image.open(orig_img_path).convert("RGB")
        inp      = TRANSFORM(img).unsqueeze(0).to(device)

        heatmap_bgr, _ = gradcam.generate(inp, class_idx=predicted_class)

        # Overlay on original image resized to 224
        orig    = cv2.imread(orig_img_path)
        orig    = cv2.resize(orig, (224, 224))
        overlay = cv2.addWeighted(orig, 0.45, heatmap_bgr, 0.55, 0)

        out_path = os.path.join(app.config['HEATMAP_FOLDER'], f"{filename_stem}_heatmap.jpg")
        cv2.imwrite(out_path, overlay)
        return f"/static/heatmaps/{filename_stem}_heatmap.jpg"
    except Exception as e:
        print(f"GradCAM error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, GIF, BMP'}), 400
    if xgb_model is None:
        return jsonify({'error': 'XGBoost classifier not loaded.'}), 500

    filepath = None
    try:
        filename      = secure_filename(file.filename)
        filepath      = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Feature extraction + XGBoost prediction
        features, _ = extract_features(filepath)
        dmat         = xgb.DMatrix(features.reshape(1, -1))
        probs        = xgb_model.predict(dmat)[0]
        prediction   = int(np.argmax(probs))
        stage_name   = DR_STAGES.get(prediction, "Unknown")
        prob_dict    = {DR_STAGES[i]: float(p) for i, p in enumerate(probs)}

        # GradCAM heatmap
        stem         = os.path.splitext(filename)[0]
        heatmap_url  = generate_heatmap(filepath, stem, prediction)

        # Delete upload only after heatmap generation is done
        os.remove(filepath)

        return jsonify({
            'success':      True,
            'prediction':   prediction,
            'stage':        stage_name,
            'probabilities': prob_dict,
            'heatmap_url':  heatmap_url      # None if GradCAM failed
        })

    except Exception as e:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':        'healthy',
        'models_loaded': feature_extractor is not None and xgb_model is not None,
        'gradcam':       gradcam is not None
    })


if __name__ == '__main__':
    print("Loading models...")
    load_models()
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)


