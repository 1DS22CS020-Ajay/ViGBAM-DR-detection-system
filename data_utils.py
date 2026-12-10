import os
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


def remove_black_borders(image, threshold=10):
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return image
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    cropped = image[y:y+h, x:x+w]
    return cropped


def circular_crop(image, sigmaX=10):
    height, width = image.shape[:2]
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    _, thresh = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return image
    largest_contour = max(contours, key=cv2.contourArea)
    (center_x, center_y), radius = cv2.minEnclosingCircle(largest_contour)
    center = (int(center_x), int(center_y))
    radius = int(radius)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigmaX)
    mask = mask.astype(np.float32) / 255.0
    if len(image.shape) == 3:
        mask = np.expand_dims(mask, axis=2)
        mask = np.repeat(mask, 3, axis=2)
    result = (image.astype(np.float32) * mask).astype(np.uint8)
    return result


def apply_histogram_equalization(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l_equalized = clahe.apply(l)
        lab_equalized = cv2.merge([l_equalized, a, b])
        result = cv2.cvtColor(lab_equalized, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        result = clahe.apply(image)
    return result


def preprocess_image(image_path, apply_border_removal=True, apply_circular=True, apply_hist_eq=True):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    if apply_border_removal:
        image = remove_black_borders(image, threshold=10)
    if apply_circular:
        image = circular_crop(image, sigmaX=10)
    if apply_hist_eq:
        image = apply_histogram_equalization(image, clip_limit=2.0, tile_grid_size=(8, 8))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image)
    return pil_image


class DRDataset(Dataset):
    """Custom Dataset for Diabetic Retinopathy Detection compatible with notebook code."""
    def __init__(self, csv_file, root_dir, transform=None, apply_preprocessing=True, is_test=False):
        if isinstance(csv_file, str):
            self.data_frame = pd.read_csv(csv_file)
        else:
            self.data_frame = csv_file
        self.root_dir = root_dir
        self.transform = transform
        self.apply_preprocessing = apply_preprocessing
        self.is_test = is_test

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        filename = self.data_frame.iloc[idx, 0]
        img_name = os.path.join(self.root_dir, filename + '.png')
        if not os.path.exists(img_name):
            img_name = os.path.join(self.root_dir, filename + '.jpg')
        if self.apply_preprocessing:
            image = preprocess_image(img_name, apply_border_removal=True, apply_circular=True, apply_hist_eq=True)
        else:
            image = Image.open(img_name).convert('RGB')
        if not self.is_test:
            label = self.data_frame.iloc[idx, 1]
            label = torch.tensor(int(label), dtype=torch.long)
        if self.transform:
            image = self.transform(image)
        if self.is_test:
            return image, filename
        else:
            return image, label
