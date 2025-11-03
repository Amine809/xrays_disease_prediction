# Chest X-Ray Analysis: Multi-Task Learning for Segmentation and Classification

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Dataset](#dataset)
5. [Requirements](#requirements)
6. [Installation](#installation)
7. [Usage](#usage)
8. [Model Architecture](#model-architecture)
9. [Training Details](#training-details)
10. [Evaluation Metrics](#evaluation-metrics)
11. [Results](#results)
12. [Code Structure](#code-structure)
13. [Notebook Walkthrough](#notebook-walkthrough)
14. [Inference](#inference)
15. [Troubleshooting](#troubleshooting)

---

## 🎯 Project Overview

This project implements a **multi-task deep learning model** for chest X-ray analysis that simultaneously performs:
- **Semantic Segmentation**: Identifies and highlights abnormal regions in chest X-ray images
- **Multi-Label Classification**: Detects 14 different thoracic pathologies in chest X-ray images

The model combines a **UNet-based segmentation network** with a **ConvNeXt-based classifier** to provide comprehensive analysis of chest radiographs. This dual-task approach allows the model to both localize abnormalities (segmentation) and classify specific pathologies (classification), making it useful for medical imaging applications.

### Key Capabilities
- ✅ Detects 14 different chest pathologies simultaneously
- ✅ Generates segmentation masks highlighting abnormal regions
- ✅ Handles multi-label classification (images can have multiple findings)
- ✅ Uses pseudo-mask generation for training segmentation without ground truth masks
- ✅ Provides probability scores for each pathology
- ✅ Visualizes predictions with overlay masks

---

## ✨ Features

### 1. **Multi-Label Classification (14 Classes)**
The model can detect the following thoracic pathologies:
- Atelectasis
- Cardiomegaly
- Effusion
- Infiltration
- Mass
- Nodule
- Pneumonia
- Pneumothorax
- Consolidation
- Edema
- Emphysema
- Fibrosis
- Pleural_Thickening
- Hernia

### 2. **Semantic Segmentation**
- Generates pseudo-masks using image processing techniques
- Highlights lung regions and abnormal areas
- Uses CLAHE (Contrast Limited Adaptive Histogram Equalization) for enhancement
- Applies morphological operations for mask refinement

### 3. **Advanced Deep Learning Techniques**
- Transfer learning with pre-trained models
- Data augmentation for improved generalization
- Combined loss function (Dice + BCE for segmentation, BCE for classification)
- Learning rate scheduling with cosine annealing
- Model checkpointing and early stopping based on validation AUC

---

## 🏗️ Architecture

The project uses a **combined architecture** that consists of two parallel branches:

```
Input Image (256x256x3)
        │
        ├─── UNet (ResNet34 Encoder) ────> Segmentation Mask (256x256x1)
        │
        └─── ConvNeXt-Tiny ────────────> Classification Logits (14 classes)
```

### Components:
1. **Segmentation Branch**: UNet with ResNet34 encoder (ImageNet pretrained)
2. **Classification Branch**: ConvNeXt-Tiny (ImageNet pretrained)
3. **Loss Weighting**: Configurable balance between segmentation and classification losses

---

## 📊 Dataset

### Dataset Information
- **Source**: NIH Chest X-Ray Dataset (sample subset from Kaggle)
- **Dataset Name**: `nih-chest-xrays/sample`
- **Format**: Chest X-ray images with CSV labels
- **Classes**: 14 pathology classes (excluding "No Finding")

### Data Preprocessing
1. **Filtering**: Removes images with only "No Finding" labels
2. **Label Parsing**: Converts string labels to multi-hot encoded vectors
3. **Split**: 80% training, 20% validation
4. **Augmentation**:
   - Horizontal flip (50% probability)
   - Rotation (±10 degrees)
   - Brightness/Contrast adjustment
   - Shift, scale, and rotate transformations

### Pseudo-Mask Generation
Since ground truth segmentation masks are not available, the code generates pseudo-masks using:
- CLAHE for contrast enhancement
- Otsu's thresholding for lung segmentation
- Morphological operations (closing, opening)
- Contour detection for lung region identification
- Edge detection for highlighting suspicious regions

---

## 📦 Requirements

### Python Version
- Python 3.7+

### Core Dependencies
```
torch >= 1.9.0
torchvision >= 0.10.0
numpy
pandas
matplotlib
opencv-python (cv2)
Pillow (PIL)
scikit-learn
tqdm
```

### Deep Learning Libraries
```
segmentation-models-pytorch
timm
albumentations
```

### Data Access
```
kaggle
opendatasets
```

---

## 🚀 Installation

### 1. Clone or Download the Repository
```bash
cd amine_xrays
```

### 2. Install Required Packages

#### Option A: Using pip
```bash
pip install torch torchvision segmentation-models-pytorch albumentations timm kaggle opendatasets numpy pandas matplotlib opencv-python scikit-learn tqdm
```

#### Option B: Using requirements.txt (if created)
```bash
pip install -r requirements.txt
```

### 3. Setup Kaggle API
1. Download your `kaggle.json` file from [Kaggle Account Settings](https://www.kaggle.com/account)
2. Upload it when prompted during notebook execution (for Colab)
3. For local execution, place it in `~/.kaggle/kaggle.json` and set permissions:
   ```bash
   mkdir -p ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

### 4. Download Dataset
The notebook will automatically download the dataset, but you can also download it manually:
```bash
kaggle datasets download -d nih-chest-xrays/sample
unzip sample.zip -d chest_xray_data
```

---

## 💻 Usage

### Running the Notebook

#### On Google Colab:
1. Upload the notebook to Google Colab
2. Run cells sequentially
3. Upload `kaggle.json` when prompted in Cell 3

#### Locally:
1. Convert the `.py` file to a Jupyter notebook or run as a script:
   ```bash
   python amine_xrays_final_pred.py
   ```
2. Ensure you have GPU access for faster training (CUDA recommended)

### Training the Model

The training process is automatic once you run all cells. The model will:
1. Download and preprocess the dataset
2. Generate pseudo-masks
3. Split data into train/validation sets
4. Train for 15 epochs with early stopping
5. Save the best model based on validation AUC

### Hyperparameters
```python
IMG_SIZE = 256              # Input image size
BATCH_SIZE = 8              # Batch size for training
LEARNING_RATE = 1e-4        # Initial learning rate
NUM_EPOCHS = 15             # Maximum training epochs
NUM_CLASSES = 14            # Number of pathology classes
SEGMENTATION_THRESHOLD = 0.5  # Threshold for binary segmentation
```

---

## 🔬 Model Architecture

### Segmentation Model: UNet
- **Architecture**: UNet with ResNet34 encoder
- **Input**: 3-channel RGB images (256x256)
- **Output**: Single-channel segmentation mask (256x256)
- **Loss Function**: Combined Dice Loss + Binary Cross-Entropy Loss
- **Activation**: Sigmoid (applied after forward pass)

### Classification Model: ConvNeXt
- **Architecture**: ConvNeXt-Tiny (timm library)
- **Input**: 3-channel RGB images (256x256)
- **Output**: 14-dimensional logits
- **Loss Function**: Binary Cross-Entropy with Logits Loss
- **Activation**: Sigmoid (multi-label classification)

### Combined Model
- **Forward Pass**: Processes input through both branches simultaneously
- **Loss Combination**: `total_loss = 0.5 * seg_loss + 0.5 * class_loss`
- **Optimizer**: AdamW with weight decay (1e-4)
- **Scheduler**: Cosine Annealing LR scheduler

---

## 📈 Training Details

### Training Process
1. **Data Loading**: Images are loaded with augmentation (training) or normalization only (validation)
2. **Forward Pass**: Both segmentation and classification outputs are computed
3. **Loss Calculation**: Combined loss is computed and backpropagated
4. **Optimization**: AdamW optimizer updates model parameters
5. **Evaluation**: Metrics are computed on validation set after each epoch

### Loss Functions

#### Segmentation Loss
```python
seg_loss = BCE_loss(pred_mask, target_mask) + Dice_loss(pred_mask, target_mask)
```

#### Classification Loss
```python
class_loss = BCEWithLogitsLoss(pred_logits, target_labels)
```

#### Combined Loss
```python
total_loss = seg_weight * seg_loss + (1 - seg_weight) * class_loss
```

### Training Metrics Tracked
- Training segmentation loss
- Training classification loss
- Training total loss
- Training accuracy
- Validation segmentation loss
- Validation classification loss
- Validation total loss
- Validation AUC (Area Under ROC Curve)
- Validation accuracy

---

## 📊 Evaluation Metrics

### Classification Metrics
1. **AUC (Area Under ROC Curve)**: Macro-averaged across all classes
2. **Accuracy**: Overall classification accuracy
3. **Per-Class Metrics**: Individual ROC curves and confusion matrices

### Segmentation Metrics
- Visual inspection of predicted masks
- Overlay visualization with original images
- Dice coefficient (implicit in loss function)

### Visualization Tools
- Training history plots (loss curves, AUC, accuracy)
- ROC curves for each pathology class
- Confusion matrices for multi-label classification
- Sample predictions with masks and overlays

---

## 🎯 Results

The model saves multiple checkpoints:

1. **`best_combined_model_14class.pth`**: Best model based on validation AUC
2. **`unet_segmentation_model.pth`**: Segmentation branch only
3. **`convnext_classification_model.pth`**: Classification branch only
4. **`chest_xray_combined_complete.pth`**: Complete checkpoint with training history

### Expected Performance
- The model trains for 15 epochs with early stopping
- Best model is saved based on highest validation AUC
- Training and validation metrics are plotted after training

---

## 📁 Code Structure

### Cell-by-Cell Breakdown

#### **Cell 1**: Package Installation
Installs all required packages including PyTorch, segmentation models, and data processing libraries.

#### **Cell 2**: Library Imports
Imports all necessary libraries for data processing, model training, and visualization.

#### **Cell 3**: Kaggle API Setup & Dataset Download
- Sets up Kaggle API credentials
- Downloads NIH Chest X-Ray dataset
- Extracts dataset to `chest_xray_data/` directory

#### **Cell 4**: Device & Hyperparameters
- Detects available device (CUDA/CPU)
- Defines 14 pathology classes
- Sets hyperparameters (image size, batch size, learning rate, etc.)

#### **Cell 5**: Data Exploration
- Loads and examines the dataset CSV file
- Displays dataset statistics and label distribution

#### **Cell 6**: Data Preprocessing
- Filters out "No Finding" only cases
- Parses multi-label strings into binary vectors
- Calculates class distribution statistics

#### **Cell 7**: Pseudo-Mask Generation Function
Implements `generate_pseudo_mask()` function that:
- Applies CLAHE for contrast enhancement
- Uses Otsu's thresholding for lung segmentation
- Applies morphological operations
- Detects suspicious regions using edge detection

#### **Cell 8**: Dataset Class
`ChestXraySegmentationDataset` class that:
- Loads images and labels
- Generates pseudo-masks on-the-fly
- Applies transformations
- Returns image, mask, and classification labels

#### **Cell 9**: Data Augmentation
Defines augmentation pipelines:
- **Training**: Resize, horizontal flip, rotation, brightness/contrast, shift/scale/rotate
- **Validation**: Resize and normalization only

#### **Cell 10**: Data Split & Dataloaders
- Splits data into 80% train / 20% validation
- Creates PyTorch DataLoaders with appropriate batch sizes

#### **Cell 11**: Visualization of Samples
Displays sample images with their pseudo-masks and overlays

#### **Cell 12**: UNet Segmentation Model
Defines `UNetSegmentation` class using segmentation-models-pytorch

#### **Cell 13**: ConvNeXt Classifier Model
Defines `ConvNeXtClassifier` class using timm library

#### **Cell 14**: Combined Model Architecture
`CombinedModel` class that combines both segmentation and classification branches

#### **Cell 15**: Model Initialization
Initializes the combined model and prints architecture summary

#### **Cell 16**: Loss Functions & Optimizer
- Defines segmentation loss (Dice + BCE)
- Defines classification loss (BCE)
- Sets up AdamW optimizer and cosine annealing scheduler

#### **Cell 17**: Training Function
`train_epoch_combined()` function that:
- Trains one epoch
- Computes combined loss
- Returns metrics and predictions

#### **Cell 18**: Validation Function
`validate_epoch_combined()` function that:
- Validates on validation set
- Computes metrics without gradient computation

#### **Cell 19**: Metrics Calculation
`calculate_metrics()` function that computes AUC and accuracy

#### **Cell 20**: Training Loop
Main training loop that:
- Trains for 15 epochs
- Saves best model based on validation AUC
- Tracks training history

#### **Cell 21**: Training History Visualization
Plots training curves for:
- Segmentation loss
- Classification loss
- Total loss
- Validation AUC
- Accuracy

#### **Cell 22**: Load Best Model
Loads the best saved model for inference

#### **Cell 23**: Prediction Function
`predict_combined()` function for making predictions on new images

#### **Cell 24**: Visualization of Predictions
`visualize_combined_prediction()` function that displays:
- Original image
- Segmentation mask
- Overlay
- Classification probabilities

#### **Cell 25**: Visualize Multiple Predictions
Displays predictions on 5 validation samples

#### **Cell 26**: Batch Prediction Visualization
Visualizes a batch of predictions side-by-side

#### **Cell 28**: Confusion Matrix
Plots confusion matrices for each pathology class

#### **Cell 29**: ROC Curves
Plots ROC curves for all 14 classes

#### **Cell 30**: Save Models
Saves individual and combined model checkpoints

#### **Cell 31**: Inference Function
`predict_new_image()` function for complete inference pipeline

#### **Cell 32**: Interactive Demo
`demo_prediction()` function for interactive prediction demonstration

#### **Cell 33**: Single Image Prediction
Example code for predicting on a single new image

---

## 🔍 Inference

### Making Predictions on New Images

#### Method 1: Using the Prediction Function
```python
from amine_xrays_final_pred import predict_new_image, CombinedModel, val_transform, CLASSES, device

# Load model
model = CombinedModel(num_classes=14)
model.load_state_dict(torch.load('best_combined_model_14class.pth'))
model.eval()

# Predict on new image
original_image, results = predict_new_image(
    model, 
    'path/to/image.png', 
    val_transform, 
    device, 
    CLASSES
)

# Access results
print("Classification Results:")
for cls, pred in results['classification'].items():
    if pred['predicted']:
        print(f"{cls}: {pred['probability']:.4f}")
```

#### Method 2: Using the Combined Prediction Function
```python
original_image, seg_mask, class_probs = predict_combined(
    model, 
    'path/to/image.png', 
    val_transform, 
    device
)

# Process segmentation mask
abnormal_regions = seg_mask > 0.5

# Process classification probabilities
predicted_classes = []
for i, prob in enumerate(class_probs):
    if prob > 0.5:
        predicted_classes.append(CLASSES[i])
```

---

## 🛠️ Troubleshooting

### Common Issues

#### 1. **Kaggle API Authentication Error**
- **Problem**: Cannot download dataset
- **Solution**: 
  - Ensure `kaggle.json` is correctly placed
  - Check file permissions (`chmod 600 ~/.kaggle/kaggle.json`)
  - Verify API credentials are valid

#### 2. **CUDA Out of Memory**
- **Problem**: GPU runs out of memory during training
- **Solution**:
  - Reduce `BATCH_SIZE` (e.g., from 8 to 4)
  - Reduce `IMG_SIZE` (e.g., from 256 to 224)
  - Use mixed precision training

#### 3. **Image Not Found Error**
- **Problem**: `FileNotFoundError` when loading images
- **Solution**:
  - Check image paths in the dataset
  - Verify dataset structure matches expected format
  - Update path resolution logic in `ChestXraySegmentationDataset`

#### 4. **Import Errors**
- **Problem**: Module not found errors
- **Solution**:
  - Install missing packages: `pip install <package_name>`
  - Ensure you're using the correct Python environment
  - Check package versions compatibility

#### 5. **Model Performance Issues**
- **Problem**: Poor validation metrics
- **Solution**:
  - Increase number of epochs
  - Adjust learning rate
  - Try different data augmentation strategies
  - Increase model capacity

### Performance Optimization Tips

1. **Use GPU**: Training is significantly faster on GPU
2. **Adjust Batch Size**: Larger batch sizes for faster training (if memory allows)
3. **Mixed Precision**: Use `torch.cuda.amp` for faster training
4. **Data Loading**: Increase `num_workers` in DataLoader for faster data loading

---

## 📝 Notes

- **Pseudo-Masks**: The segmentation uses pseudo-masks generated from image processing, not ground truth masks. This is a limitation but allows training without annotated segmentation data.
- **Multi-Label Classification**: Images can have multiple pathologies simultaneously, which is why binary cross-entropy is used instead of softmax.
- **Class Imbalance**: The dataset may have imbalanced classes. Consider using weighted loss or focal loss for better performance.
- **Medical Disclaimer**: This model is for educational/research purposes only and should not be used for clinical diagnosis without proper validation.

---

## 🔗 References

- **NIH Chest X-Ray Dataset**: [Kaggle](https://www.kaggle.com/datasets/nih-chest-xrays/sample)
- **Segmentation Models PyTorch**: [GitHub](https://github.com/qubvel/segmentation_models.pytorch)
- **ConvNeXt**: [Paper](https://arxiv.org/abs/2201.03545)
- **UNet**: [Paper](https://arxiv.org/abs/1505.04597)

---

## 📄 License

This project is for educational and research purposes. Please refer to the original dataset licenses for usage restrictions.

---

## 👤 Author

This notebook was created for chest X-ray analysis using multi-task deep learning.

---

## 🙏 Acknowledgments

- NIH for providing the chest X-ray dataset
- The open-source community for excellent deep learning libraries
- PyTorch team for the framework
- Segmentation Models PyTorch and TIMM for pre-trained models

---

**Last Updated**: 2024

For questions or issues, please refer to the code comments or create an issue in the repository.

