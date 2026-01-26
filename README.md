
# Skin Diseases Classification using CNN

A convolutional neural network (CNN) project to classify skin disease images. This repository contains code, notebooks, and resources for training, evaluating and running inference with CNN models on skin lesion datasets. The project focuses on building an end-to-end pipeline: data preparation → model training → evaluation → inference.

> NOTE: This README is written to be framework-agnostic. Update the dataset name, exact commands, and dependencies to match the contents of this repository (e.g., TensorFlow/Keras or PyTorch specifics).

## Table of contents
- [Project Overview](#project-overview)
- [Key features](#key-features)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
  - [Prepare dataset](#prepare-dataset)
  - [Train](#train)
  - [Evaluate](#evaluate)
  - [Inference / Predict](#inference--predict)
- [Model architecture](#model-architecture)
- [Results and metrics](#results-and-metrics)
- [Repository structure](#repository-structure)
- [How to reproduce experiments](#how-to-reproduce-experiments)
- [Contributing](#contributing)
- [License](#license)
- [Contact](#contact)

## Project overview
Skin diseases can present visually similar patterns that are ideally suited for computer vision solutions. This project trains convolutional neural networks to classify skin lesion images into multiple disease classes (e.g., melanoma, nevus, benign keratosis, etc.). The pipeline includes data loading and augmentation, model training with checkpoints, and evaluation using common classification metrics.

## Key features
- Simple and modular CNN training code
- Data preprocessing and augmentation utilities
- Training scripts with checkpointing and logging
- Scripts/notebooks for evaluation and visualization (confusion matrix, ROC curves, Grad-CAM)
- Example inference script for single-image predictions

## Dataset
Replace this section with the dataset actually used in the repository. Common skin lesion datasets include:
- HAM10000 (a large collection of multi-source dermatoscopic images)
- ISIC Challenge datasets

Please ensure dataset licensing and usage rights before publishing or sharing derivatives.

Suggested dataset layout:
```
data/
  train/
    class_1/
      img1.jpg
      img2.jpg
    class_2/
      ...
  val/
    class_1/
    class_2/
  test/
    class_1/
    class_2/
```

## Requirements
Minimum environment:
- Python 3.8+
- numpy
- pandas
- scikit-learn
- pillow (PIL)
- matplotlib
- A deep learning framework: TensorFlow (>=2.x) / Keras or PyTorch
- (optional) jupyter or jupyterlab for notebooks
- (optional) CUDA/cuDNN if using GPU acceleration

If this repo already contains a `requirements.txt` or `environment.yml`, install from it instead.

## Installation
1. Clone the repository:
   ```
   git clone https://github.com/peta2005/Skin-Diseases-Classification-using-CNN.git
   cd Skin-Diseases-Classification-using-CNN
   ```

2. Create and activate a virtual environment (example with venv):
   ```
   python -m venv venv
   source venv/bin/activate    # macOS/Linux
   venv\Scripts\activate       # Windows
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   or install common packages manually:
   ```
   pip install numpy pandas scikit-learn pillow matplotlib tensorflow
   # or
   pip install torch torchvision
   ```

## Quick Start

### Prepare dataset
- Place images into the `data/` folder as described above.
- If needed, run any provided preprocessing script, for example:
  ```
  python scripts/preprocess.py --input raw_data/ --output data/ --img-size 224
  ```

### Train
Example training command (update according to actual script names / args):
```
python train.py \
  --data-dir data \
  --model resnet50 \
  --epochs 50 \
  --batch-size 32 \
  --lr 1e-4 \
  --output-dir outputs/experiment_1
```
Common options:
- --model: backbone or architecture to use
- --img-size: input resolution
- --pretrained: use ImageNet pretrained weights (True/False)
- --resume: checkpoint path to resume training

Training will save model checkpoints and logs (e.g., TensorBoard-compatible) to the `outputs/` directory.

### Evaluate
Example evaluation:
```
python evaluate.py --data-dir data/test --checkpoint outputs/experiment_1/best_model.pth --batch-size 32
```
Evaluation scripts typically produce:
- Accuracy, precision, recall, F1-score
- Confusion matrix
- ROC and AUC per class

### Inference / Predict
Single-image inference:
```
python predict.py --image sample.jpg --checkpoint outputs/experiment_1/best_model.pth --labels labels.json
```
Batch inference example:
```
python predict_batch.py --input-dir images_to_predict/ --checkpoint outputs/experiment_1/best_model.pth --output results.csv
```

## Model architecture
Provide a short summary here of the model(s) used in this repo. Example:
- Base CNN: ResNet-50 / MobileNetV2 / custom CNN
- Input: RGB images resized to 224x224
- Output: Softmax over N classes
- Loss: Cross-entropy (optionally with class weighting or focal loss)
- Optimizer: Adam / SGD with momentum
- Learning rate schedule: ReduceLROnPlateau / CosineAnnealing / StepLR

Replace with the exact architecture details implemented in your code.

## Results and metrics
Include final reported metrics (examples — replace with your experiment results):
- Test accuracy: 0.87
- Macro F1-score: 0.81
- Per-class precision/recall: (table or chart)
- AUC (macro): 0.92

Add links or images of training curves, confusion matrix, ROC curves, and Grad-CAM visualizations.

## Repository structure
Adjust to match the actual repository layout. Example:
```
.
├── data/                       # expected dataset layout (not included)
├── notebooks/                  # EDA and training notebooks
├── models/                     # model definitions
├── scripts/                    # data preparation and utility scripts
├── train.py                    # training entrypoint
├── evaluate.py                 # evaluation script
├── predict.py                  # inference script
├── requirements.txt
└── README.md
```

## How to reproduce experiments
1. Prepare dataset in the expected folder structure.
2. Create the environment and install dependencies.
3. Run training with saved hyperparameters:
   ```
bash scripts/run_experiment.sh configs/exp1.yaml
   ```
   or with the direct command shown in [Train](#train).
4. Evaluate saved model on held-out test set.

For exact hyperparameters, check configuration files in `configs/` or experiment scripts.

## Contributing
Contributions are welcome. Suggested workflow:
- Fork the repository
- Create a feature branch
- Add tests or notebooks (if applicable)
- Open a pull request describing changes

Please follow coding style, include clear commit messages, and add documentation for new features.

## License
Specify the license used by this project (e.g., MIT, Apache-2.0). If no license file is present, add one to clarify reuse terms.

Example:
```
MIT License
```

## Acknowledgements and references
- Mention any datasets used (HAM10000, ISIC, etc.)
- Cite related literature or repos if applicable
- Mention libraries and pre-trained models used (ImageNet, torchvision, TensorFlow Hub, etc.)

## Contact
Maintainer: peta2005 (GitHub)
For questions or issues, open a GitHub issue in this repository.

---
