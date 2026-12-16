# smart-waste-classifier
An AI-powered waste classification system using Python, PyTorch and computer vision.
# ♻️ Smart Waste Classification System

An AI-powered image classification project that identifies common household waste from an image and suggests a waste category. Built with Python and PyTorch, with a simple web interface for trying predictions.

> **Project status:** Planning / initial development  
> **Developer:** Solo project  
> **Target:** Beginner-friendly machine learning project with a polished GitHub presentation

---

## Table of contents

- [Project overview](#project-overview)
- [What the system will do](#what-the-system-will-do)
- [Planned features](#planned-features)
- [Technology stack](#technology-stack)
- [Dataset](#dataset)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Mac setup](#mac-setup)
- [Running the project](#running-the-project)
- [Development roadmap](#development-roadmap)
- [Evaluation](#evaluation)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future improvements](#future-improvements)
- [References](#references)

## Project overview

Sorting waste correctly is an important step in recycling. This project uses a computer vision model to classify an uploaded image into one of six categories:

1. Cardboard
2. Glass
3. Metal
4. Paper
5. Plastic
6. General trash

The first version will focus on **one main waste item per image**. It is an image-classification project, not an object-detection system: it predicts the main category in the image rather than drawing boxes around multiple objects.

## What the system will do

A user will be able to:

1. Open the web app.
2. Upload a JPG, JPEG, or PNG image of a waste item.
3. View the predicted category and confidence score.
4. See a short disposal/recycling note for that category.

The app should also handle unsupported files and low-confidence predictions with clear messages rather than presenting every prediction as certain.

## Planned features

### Minimum viable version

- Six-category image classifier.
- Training and validation pipeline.
- Separate test-set evaluation.
- Prediction script for a single image.
- Saved model checkpoint and class-label mapping.
- Streamlit interface for image upload and prediction.

### Polish features

- Display the top three predictions.
- Show a confidence score and a low-confidence warning.
- Show example images and a class-distribution chart.
- Display a confusion matrix and per-class precision, recall, and F1-score.
- Include screenshots or a short demo GIF in this README after the app is working.

## Technology stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Main programming language |
| PyTorch + Torchvision | Model training and image transforms |
| Pillow | Loading images |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | Charts and evaluation visuals |
| scikit-learn | Classification metrics and confusion matrix |
| Streamlit | Simple interactive web app |
| VS Code | Code editor |
| Git + GitHub | Version control and project portfolio |

**Why PyTorch?** It is widely used for deep learning and supports Apple Silicon GPU acceleration through the Metal Performance Shaders (MPS) backend when the Mac and software versions are compatible. The project will automatically fall back to CPU if MPS is unavailable.

## Dataset

### Recommended starting dataset: TrashNet

Use [TrashNet](https://github.com/garythung/trashnet) for the first version. It contains 2,527 images across six classes: cardboard, glass, metal, paper, plastic, and trash.

The dataset is a good beginner starting point because its labels match the six categories planned for this project. However, it is relatively small and many images have a plain, light background. A model that performs well on this dataset may not perform equally well on messy real-world photos.

**Important:** Check the dataset repository's usage and citation requirements. Keep the dataset outside Git; do not upload the image archive to this project's GitHub repository.

### Possible extension: 12-class Garbage Classification

After the six-class version works, consider the [Garbage Classification (12 classes) dataset on Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification). It contains more categories, including biological waste, clothes, shoes, and batteries. Expanding to it requires deciding how the new labels map to the app's categories and retraining/evaluating the model.

### Dataset folder format

Arrange the downloaded images into class-named folders. The training pipeline will use the folder names as labels.

```text
data/
└── raw/
    └── garbage/
        ├── cardboard/
        ├── glass/
        ├── metal/
        ├── paper/
        ├── plastic/
        └── trash/
```

Create separate train, validation, and test splits in code (or in generated folders). Use a **stratified split** so each category is represented in each split. A reasonable starting split is 70% train, 15% validation, and 15% test.

Keep the test set untouched until final evaluation. Do not tune the model repeatedly against the test set.

## How it works

```text
Waste image
    |
    v
Image validation and preprocessing
    |
    v
Trained image classification model
    |
    v
Predicted category + confidence
    |
    v
Disposal guidance shown in the web app
```

The first model will use **transfer learning** with a lightweight pretrained model such as MobileNetV3. Instead of learning every visual feature from zero, the project will adapt an existing image model to the six waste categories.

## Project structure

The repository will grow into this structure as each milestone is completed:

```text
smart-waste-classifier/
├── app.py                  # Streamlit user interface
├── train.py                # Model training entry point
├── evaluate.py             # Test-set evaluation
├── predict.py              # Prediction for one image
├── requirements.txt        # Python dependencies
├── README.md
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── data.py              # Dataset loading and splits
│   ├── model.py             # Model setup and classifier head
│   ├── train_utils.py       # Training and validation helpers
│   └── labels.py            # Class names and disposal notes
│
├── models/
│   └── .gitkeep             # Trained model files are not committed by default
│
├── notebooks/
│   └── 01_dataset_exploration.ipynb
│
├── outputs/
│   ├── figures/
│   └── metrics/
│
└── data/
    └── raw/                 # Downloaded dataset (not committed)
```

The exact structure may be simplified while learning. It is better to build and understand a small working version than to create many empty files at the beginning.

## Mac setup

These instructions are for macOS and an Apple Silicon Mac. Use Terminal (or the VS Code integrated terminal).

### 1. Install the basic tools

- Install [Python 3](https://www.python.org/downloads/macos/) (Python 3.10 or later).
- Install [VS Code](https://code.visualstudio.com/).
- Install Apple's command-line developer tools:

```bash
xcode-select --install
```

Check Python:

```bash
python3 --version
```

### 2. Create the project folder

```bash
mkdir smart-waste-classifier
cd smart-waste-classifier
code .
```

If `code .` is not recognized, open VS Code manually and choose **File → Open Folder**.

### 3. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

When it is active, the terminal prompt normally shows `(.venv)`.

### 4. Install dependencies

Create a `requirements.txt` file with:

```text
torch
torchvision
numpy
pillow
matplotlib
seaborn
scikit-learn
streamlit
tqdm
```

Then install:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Check PyTorch and Mac GPU availability

Run this in the activated environment:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('MPS available:', torch.backends.mps.is_available())"
```

If MPS is available, the training script can use it. Otherwise, it can use the CPU. Apple documents the MPS requirements and setup [here](https://developer.apple.com/metal/pytorch/).

A typical device-selection snippet for the future training code is:

```python
import torch

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using:", device)
```

On a Mac, CUDA is generally not the relevant GPU backend; the MPS check is the important one.

## Running the project

The commands below are the intended interface once the corresponding scripts have been implemented. They will not work until those files and the trained model exist.

```bash
# Train the model
python train.py

# Evaluate on the held-out test set
python evaluate.py

# Predict one image
python predict.py --image path/to/waste_image.jpg

# Launch the web app
streamlit run app.py
```

## Development roadmap

Build the project in small, testable stages. Do not start with the web app or a complicated model.

| Milestone | Work to complete | Deliverable |
|---|---|---|
| 1. Environment | Create repository, virtual environment, install packages, verify PyTorch | Working Python setup |
| 2. Dataset | Download TrashNet, inspect labels, count images, view samples | Dataset overview notebook |
| 3. Data pipeline | Create stratified train/validation/test splits and image transforms | Reusable data loader |
| 4. Baseline | Train a small CNN or a simple transfer-learning model | First saved model |
| 5. Improve | Try augmentation, learning-rate changes, and class balancing if needed | Comparison of experiments |
| 6. Evaluate | Calculate accuracy, precision, recall, F1-score, and confusion matrix | Honest test report |
| 7. Predict | Load the saved model and predict a single image | Working prediction script |
| 8. Web app | Build upload, preview, prediction, and disposal guidance screens | Streamlit demo |
| 9. Portfolio polish | Add screenshots, setup instructions, limitations, and results | Internship-ready GitHub repository |

### Suggested order for a solo beginner

- **First:** Get the environment and dataset working.
- **Next:** Train one baseline model. Do not chase a high accuracy number immediately.
- **Then:** Make predictions on images the model has never seen.
- **Finally:** Build the app and improve the documentation.

A realistic first version can be completed over several focused weeks. The time depends on how much time you can spend each week and how much debugging is needed.

## Evaluation

Do not report only accuracy. The dataset is imbalanced (for example, the original TrashNet has far fewer `trash` images than `paper` images), so a model can hide poor performance on a smaller class behind a reasonable overall score.

Report:

- Test accuracy.
- Precision, recall, and F1-score for every class.
- Macro F1-score.
- Confusion matrix.
- A few correct and incorrect prediction examples.

Record the split method, random seed, image size, model architecture, and training settings so the experiment can be repeated.

**Do not invent or estimate results.** Add your actual measured metrics here after completing evaluation:

| Metric | Result |
|---|---:|
| Test accuracy | To be measured |
| Macro F1-score | To be measured |
| Model architecture | To be selected |
| Test images | To be recorded |

## Limitations and responsible use

- This is a learning and demonstration project, not a certified waste-management tool.
- The model predicts from the visual patterns in its training data. It may fail on dirty, crushed, partially hidden, or unfamiliar items.
- Real recycling rules vary by location. Disposal tips in the app should be presented as general guidance, with a reminder to follow local municipal rules.
- A confidence score is not a guarantee that a prediction is correct.
- The initial classifier expects one main item in an image. Multiple objects may confuse it.

## Future improvements

Once the six-class classifier is reliable, possible extensions include:

- Add more waste categories such as batteries and biological waste.
- Collect original photos in varied lighting and backgrounds for a more realistic test set.
- Add an “unknown / not sure” outcome for low-confidence predictions.
- Compare MobileNetV3 with another lightweight architecture.
- Deploy the Streamlit app so recruiters can try it without installing Python.
- Explore object detection only as a separate advanced version for images containing multiple objects.

## References

- [TrashNet dataset and original project](https://github.com/garythung/trashnet)
- [TrashNet project report — Thung and Yang, Stanford CS229](https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf)
- [Garbage Classification (12 classes), Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)
- [PyTorch on Apple Silicon — Apple Developer](https://developer.apple.com/metal/pytorch/)
- [PyTorch MPS backend documentation](https://docs.pytorch.org/docs/stable/notes/mps.html)

---

## Contributing

This is currently a solo learning project. Suggestions and constructive feedback are welcome.

## License

Choose a license for your own source code before publishing (for example, MIT). Check and respect the dataset's separate license and attribution requirements; a code license does not automatically apply to dataset images.
