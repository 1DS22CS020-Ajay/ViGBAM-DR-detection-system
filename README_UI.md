# Diabetic Retinopathy Detection - Web UI

This project provides a complete web interface for Diabetic Retinopathy (DR) classification using VGG16+CBAM features and a Random Forest classifier.

## Components

1. **Random Forest Classifier** (`rf_clasifier.py`) - Trains a Random Forest on VGG16+CBAM features
2. **Flask Backend** (`app.py`) - Serves the model via REST API
3. **Web UI** (`templates/index.html`) - Modern, responsive frontend for image upload and prediction

## Setup Instructions

### 1. Train the Random Forest Classifier (if not already done)

First, ensure you have:
- `classifier.pt` - Your trained VGG16+CBAM model
- Training data CSV file with columns: `id_code`, `diagnosis`
- Training images directory

Update the paths in `rf_clasifier.py` and run:

```python
python rf_clasifier.py
```

This will create `rf_classifier.pkl` file.

### 2. Install Required Dependencies

```bash
pip install flask torch torchvision scikit-learn joblib pillow numpy pandas werkzeug
```

### 3. Update Paths

Before running, make sure:
- `classifier.pt` is in the project root directory
- `rf_classifier.pkl` is in the project root directory (or update path in `app.py`)

### 4. Run the Flask Application

```bash
python app.py
```

The server will start on `http://localhost:5000`

### 5. Open in Browser

Navigate to `http://localhost:5000` in your web browser.

## Usage

1. **Upload Image**: Click the upload area or drag and drop a fundus image
2. **Preview**: The uploaded image will be displayed
3. **Predict**: Click the "Predict DR Stage" button
4. **View Results**: 
   - Predicted DR stage (0-4)
   - Stage name (No DR, Mild NPDR, etc.)
   - Probability distribution for all stages

## DR Stage Classification

- **0 - No DR**: No diabetic retinopathy detected
- **1 - Mild NPDR**: Mild Non-Proliferative Diabetic Retinopathy
- **2 - Moderate NPDR**: Moderate Non-Proliferative Diabetic Retinopathy
- **3 - Severe NPDR**: Severe Non-Proliferative Diabetic Retinopathy
- **4 - PDR**: Proliferative Diabetic Retinopathy

## File Structure

```
.
├── app.py                 # Flask backend server
├── rf_clasifier.py        # Random Forest training script
├── classifier.pt          # Trained VGG16+CBAM model
├── rf_classifier.pkl      # Trained Random Forest model
├── templates/
│   └── index.html        # Web UI frontend
└── uploads/              # Temporary upload directory (auto-created)
```

## API Endpoints

- `GET /` - Serve the web UI
- `POST /predict` - Upload image and get prediction
  - Request: Form data with `file` field
  - Response: JSON with `prediction`, `stage`, and `probabilities`
- `GET /health` - Health check endpoint

## Troubleshooting

1. **Model not found**: Ensure `classifier.pt` and `rf_classifier.pkl` exist in the project root
2. **Import errors**: Make sure all dependencies are installed in your virtual environment
3. **CUDA errors**: The app will automatically use CPU if CUDA is not available
4. **Port already in use**: Change the port in `app.py` (last line)

## Notes

- Maximum file size: 16MB
- Supported formats: PNG, JPG, JPEG, GIF, BMP
- Images are automatically resized to 224x224 for model input
- Uploaded files are automatically deleted after prediction

