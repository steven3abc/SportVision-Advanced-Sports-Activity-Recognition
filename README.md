# SportVision: Advanced Sports Activity Recognition

A deep learning-based sports activity recognition system that can identify 12 different sports from images. Built with a modernized Inception architecture, this project demonstrates high accuracy in classifying various sports activities through computer vision techniques.

> **Note:** The dataset used in this project is proprietary and not publicly available. While the trained model weights (`w_312552053.pth`) are provided, the training and test datasets are not included in this repository.

## Project Structure

```
.
├── net.py          # Model definition
├── train.py        # Training script
├── test.py         # Testing/inference script
├── train.csv       # Training labels
└── w_312552053.pth # Trained model weights
```

## Model Architecture

### Key Differences from Original Inception (GoogLeNet)

1. **Modern Components**
   - Added BatchNorm after every convolution for better training stability
   - Incorporated Instance Normalization for input preprocessing
   - Uses AdaptiveAvgPool for flexible input sizes
   - Simplified design by removing auxiliary classifiers

2. **Enhanced Normalization**
   - Input normalization using InstanceNorm2d
   - BatchNorm throughout the network
   - Strategic dropout in classifier head

3. **Modified Classifier Head**
   - Progressive dimensionality reduction
   - Multiple fully connected layers with gradual width reduction
   - Final output adapted for 12-class classification

### Architectural Details

1. **Pre-processing Stage**
   - Instance Normalization (3 channels)
   - Initial layers: 7x7 conv → maxpool → 1x1 conv → 3x3 conv → maxpool
   - Modern normalization strategy with BatchNorm and ReLU

2. **Inception Modules**
   Parallel branches in each module:
   - Branch 1: 1x1 Conv
   - Branch 2: 1x1 Conv → 3x3 Conv
   - Branch 3: 1x1 Conv → 5x5 Conv
   - Branch 4: MaxPool → 1x1 Conv
   Features:
   - BatchNorm + ReLU after each convolution
   - Concatenation of branch outputs
   - Progressive channel expansion

3. **Classifier Head**
   - Global Average Pooling (1x1)
   - Dropout (p=0.4)
   - Fully Connected layers: 1024 → 512 → 256 → 128 → 64 → num_classes

## Training Configuration

- Batch Size: 128
- Epochs: 50
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Learning Rate Scheduler: ReduceLROnPlateau
  - factor=0.2
  - patience=2
  - mode='min'

## Usage

### Environment Setup

```bash
# Using conda (recommended)
conda env create -f env.yml
conda activate <env_name>

# Or with pip
pip install torch torchvision numpy pandas opencv-python
```

### Training

```bash
python train.py
```

This will:
- Load training data from `dataset/train/`
- Read labels from `train.csv`
- Save trained weights to `w_312552053.pth`

### Interactive Prediction

```bash
python run.py
```

This will:
- Open a file dialog for selecting an image
- Process the image using the trained model
- Display the predicted sport category

Supported Sports Categories:
1. Horseshoes
2. Ice Climbing
3. Polo
4. Rock Climbing
5. Air Hockey
6. Baton Twirling
7. Sumo Wrestling
8. Cricket
9. Golf
10. Tennis
11. Rowing
12. Track Cycling

### Batch Testing/Inference

```bash
python test.py
```

- Input: Images in `dataset/test/`
- Output: Predictions in `pred_312552053.csv`
- Uses: Trained weights from `w_312552053.pth`

## Data Format Specifications

### Dataset Note
The dataset used in this project consists of:
- Training set: Sports activity images with corresponding labels
- Test set: Unlabeled images for prediction
- Total of 12 different sports categories
- Proprietary dataset used for educational purposes
- Not included in this repository due to licensing restrictions

### Training Data Format
- Images: Should be placed in `dataset/train/` directory
- Labels: `train.csv` with columns:
  - `name`: Image filename (e.g., `0.jpg`)
  - `label`: Class label (0-11)

### Testing/Inference Format
- Input: Images should be placed in `dataset/test/` directory
- Output: `pred_312552053.csv` containing:
  - `name`: Image filename
  - `label`: Predicted class (0-11)

For using your own data, ensure it follows the same format structure as specified above.

## Technical Notes

1. **Architectural Improvements**
   - Added modern deep learning best practices
   - Enhanced normalization strategy
   - Simplified yet powerful structure
   - More robust training characteristics

2. **Network Depth**
   - Approximately 20 layers deep
   - Maintains efficient feature extraction
   - Balanced depth vs computational cost

3. **Feature Extraction**
   - Multi-scale feature capture (1x1, 3x3, 5x5 convolutions)
   - Dimensional reduction using 1x1 convolutions
   - Progressive channel expansion for rich feature representation

## License
MIT License – see [LICENSE](./LICENSE) for details.