# 🌴 Saudi Date Variety Classifier

Classify photos of Saudi date fruits into **9 varieties** using deep learning, transfer learning and fine-tuning, then deploy the best model with **ONNX** and a **live webcam demo**.

---

## 1. Project Overview

This project trains and compares five image-classification models on a dataset of Saudi date fruits. It covers the full pipeline:

- data exploration
- preprocessing and augmentation
- a CNN built from scratch
- three pretrained models used as frozen feature extractors
- fine-tuning with class weights
- evaluation, deployment and a real-world test

**Best model:** ResNet18 fine-tuned. It reaches **96.4% test accuracy** and a **0.966 macro F1** score.

---

## 2. Problem Description

Many Saudi date varieties look very similar in color, size and texture, so they are hard to tell apart by eye, especially for buyers who are not experts. Mislabeling affects pricing, sorting and consumer trust.

**Purpose:** an automatic visual classifier that can identify the variety from a single photo. It could support:

- market sellers and buyers
- quality-sorting lines
- educational apps

**Input:** a photo of a single date fruit.

**Output:** the predicted variety name and a confidence percentage (for example, `Sokari — 97%`).

---

## 3. Dataset & Model Used

### Dataset

- **Source:** [Date Fruit Image Dataset in Controlled Environment (Kaggle)](https://www.kaggle.com/datasets/wadhasnalhamdan/date-fruit-image-dataset-in-controlled-environment)
- **Classes:** 9 Saudi date varieties: Ajwa, Galaxy, Medjool, Meneifi, Nabtat Ali, Rutab, Shaishe, Sokari, Sugaey
- **Test set:** 249 images
- **Images:** photographed in a controlled environment (consistent background and lighting)
- **Split:** 70% train / 15% validation / 15% test, stratified so every variety keeps the same proportion in each split
- **Imbalance:** some varieties have fewer images. This is handled with **class-weighted loss** (Step 12).

### Preprocessing & Augmentation

| Set | Transforms |
|---|---|
| Train | Resize to 256×256 → **random crop** 224 → **horizontal flip** (p = 0.5) → **rotation** (±15°) → **brightness jitter** (0.3) → normalize (ImageNet mean/std) |
| Validation / Test | Resize to 256×256 → center crop 224 → normalize (no augmentation) |

The augmentations simulate natural variation in position, orientation and lighting, so the model doesn't memorize the exact training photos.

### Models

| Model | Strategy |
|---|---|
| Custom CNN | 3 conv blocks trained from scratch |
| ResNet18 | Frozen feature extractor (only the last layer trained) |
| MobileNetV3-Small | Frozen feature extractor |
| EfficientNet-B0 | Frozen feature extractor |
| **ResNet18 fine-tuned** | `layer4` unfrozen, lr = 0.0001, class-weighted loss, 8 epochs |

---

## 4. Workflow / Architecture

```
Kaggle dataset
     │
     ▼
Explore & split (70/15/15, stratified)
     │
     ▼
Preprocess + augment (224×224, ImageNet normalization)
     │
     ▼
Train 5 models ──► Custom CNN
                ├─► ResNet18 / MobileNetV3 / EfficientNet-B0 (frozen)
                └─► ResNet18 fine-tuned (layer4 + weighted loss)
     │
     ▼
Evaluate on test set (Accuracy, Precision, Recall, Macro F1, Confusion Matrix)
     │
     ▼
Save best model ──► best_model.pt
     │
     ├─► Live webcam demo (OpenCV)
     └─► Export to ONNX ──► dates_classifier.onnx (runs without PyTorch)
```

---

## 5. Results & Evaluation

### Test set results

| Model | Accuracy | Precision | Recall | Macro F1 |
|---|---|---|---|---|
| **ResNet18 fine-tuned** | **0.964** | **0.968** | **0.964** | **0.966** |
| EfficientNet-B0 (frozen) | 0.876 | 0.891 | 0.875 | 0.879 |
| ResNet18 (frozen) | 0.843 | 0.877 | 0.841 | 0.848 |
| MobileNetV3-Small (frozen) | 0.815 | 0.848 | 0.812 | 0.817 |
| Custom CNN | 0.353 | 0.261 | 0.323 | 0.248 |

Precision, recall and F1 use **macro averaging**, so every variety counts equally regardless of how many images it has.

### Key findings

- **Fine-tuning made the biggest difference.** ResNet18 went from 84.3% (frozen) to 96.4% (fine-tuned). Letting the last block adapt to date textures was worth about 12 points.
- **Transfer learning beats training from scratch.** The custom CNN reached only 35.3% because the dataset is too small to learn good features from zero in a few epochs.
- **Validation alone can mislead.** MobileNetV3 tied for the best validation accuracy among the frozen models (90.8%) but dropped to 81.5% on the test set. A small validation set gives noisy estimates.
- **No overfitting** in the fine-tuned model: train and validation curves stayed close for all 8 epochs. The best epoch (7, val accuracy 98.39%) was kept automatically.
- **Model selection note:** I also tried fine-tuning MobileNetV3. It started at only 24% validation accuracy in the first epoch, so I switched to ResNet18, which started at 94%.

### Confusion matrix

![Confusion matrix](confusion_matrix.png)

The fine-tuned ResNet18 classified **240 of 249** test images correctly. There were only 9 mistakes.

| Variety | Correct / Total | Recall |
|---|---|---|
| Ajwa | 26 / 26 | 100% |
| Medjool | 21 / 21 | 100% |
| Rutab | 22 / 22 | 100% |
| Shaishe | 26 / 26 | 100% |
| Sokari | 39 / 39 | 100% |
| Nabtat Ali | 26 / 27 | 96% |
| Meneifi | 33 / 35 | 94% |
| Galaxy | 25 / 28 | 89% |
| Sugaey | 22 / 25 | 88% |

- **5 of the 9 varieties were classified perfectly.**
- **Meneifi is the main source of confusion.** It appears in 6 of the 9 mistakes: 4 photos of other varieties were predicted as Meneifi, and 2 Meneifi photos were predicted as something else.
- **Biggest single mix-up:** 2 Galaxy photos predicted as Meneifi.
- **Weakest varieties:** Sugaey (88%) and Galaxy (89%). Their mistakes are spread across Medjool, Meneifi and Sokari.
- **Why:** in the sample photos, Galaxy, Meneifi and Sugaey share a reddish-brown color and wrinkled skin. They differ mainly in shape and surface: Galaxy is shorter, rounder and has a **matte (dull) skin**, while Meneifi is a longer oval with a **glossy skin**. Ajwa is the only black variety, which is why it is never confused with anything.

### Speed & size

Inference time was measured on a laptop CPU, one photo at a time.

| Model | Macro F1 | Time per photo (ms) | Size (MB) |
|---|---|---|---|
| **ResNet18 fine-tuned** | **0.966** | 48.26 | 42.65 |
| EfficientNet-B0 (frozen) | 0.879 | 46.94 | 15.33 |
| ResNet18 (frozen) | 0.848 | 50.57 | 42.65 |
| MobileNetV3-Small (frozen) | 0.817 | **19.53** | 5.83 |
| Custom CNN | 0.248 | 25.99 | **0.36** |

**Trade-off:** MobileNetV3 is about 7× smaller and 2.5× faster than ResNet18, but about 15 points less accurate. For a phone app that identifies one photo at a time, 48 ms and 43 MB are acceptable, so **ResNet18 fine-tuned** is the chosen model: accuracy matters most when telling similar varieties apart. Fine-tuning a lighter model (MobileNetV3 or EfficientNet-B0) could give both speed and accuracy. That's listed under future improvements.

### Success and failure cases

**Successful predictions:** on 8 random test photos the model was correct every time, usually with 98–100% confidence.

![Successful predictions](success_cases.png)

**Failure cases:** the model made 9 mistakes out of 249 test photos. The most common one is **Galaxy predicted as Meneifi**.

![Failure cases](failure_cases.png)

**Why it fails:** Galaxy and Meneifi share a reddish-brown color and wrinkled skin. In the dataset photos they differ mainly in shape (Galaxy is rounder) and shine (Galaxy is matte, Meneifi is glossy). When a photo doesn't show those differences clearly, the model can mix them up.

### Real-world test

The dataset was photographed in a controlled environment. To check how the model handles real conditions, I tested it on three of my own phone photos, taken with normal room lighting and a non-white background.

![Real-world predictions](realworldimage.png)

| Photo (real variety) | Prediction | Confidence | Result |
|---|---|---|---|
| Galaxy | Galaxy | 47% | ✅ correct, low confidence |
| Meneifi | Galaxy | 52% | ❌ wrong |
| Sokari | Sokari | 83% | ✅ correct |

**What this shows:**

- **Confidence drops a lot outside the lab.** On the test set the model was usually 98–100% confident. On real photos it was 47–83%, even when it was right.
- **The background and lighting are different.** The training photos have a plain white background and studio lighting. Two of my photos were taken on a speckled granite counter with a strong shadow. This is **domain shift**: the model has never seen these conditions.
- **The mistake matches the confusion matrix.** Meneifi was predicted as Galaxy, which is the same pair the model confused most on the test set. In the dataset photos, Meneifi looks glossy and Galaxy looks matte. Under normal room lighting the Meneifi lost its shine, so that clue was probably gone.
- **Takeaway:** 96.4% test accuracy does not mean 96.4% in real life. Adding real-world photos with different backgrounds and lighting to the training data is the most important next step.

---

## 6. Deployment

- **ONNX export:** the best model is exported to `dates_classifier.onnx`, which runs with ONNX Runtime on CPU, web or mobile without PyTorch. The notebook checks that the PyTorch model and the ONNX file give the same prediction for the same photo.
- **Live webcam demo:** OpenCV reads frames from the webcam, the model classifies each frame, and the predicted variety and confidence are drawn on screen.

---

### Repository structure

```
├── Date_Fruit_Final_Project.ipynb   # full pipeline: data → training → evaluation → deployment
├── best_model.pt                    # best PyTorch model (ResNet18 fine-tuned)
├── dates_classifier.onnx            # exported ONNX model
├── *.png                            # result screenshots used in this README
├── requirements.txt
└── README.md
```

The dataset is not included. It downloads automatically from Kaggle when you run the notebook.

---

## 7. Technologies Used

- Python 3.12
- PyTorch, torchvision
- scikit-learn
- pandas, NumPy
- matplotlib, seaborn
- OpenCV
- ONNX, ONNX Runtime
- kagglehub
- Jupyter Notebook (VS Code)

---

## 8. How to Run the Project

1. Clone the repository:
   ```bash
   git clone https://github.com/Shatha404/Saudi-Date-Variety-Classifier.git
   cd Saudi-Date-Variety-Classifier
   ```
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Date_Fruit_Final_Project.ipynb` and run the cells in order. The dataset downloads automatically with `kagglehub`. If you get an authentication error, run `kagglehub.login()` first.
4. **Running locally on Windows:** set `num_workers=0` in the DataLoaders, or loading will hang.
5. **Webcam demo (Step 18):** a separate window opens. Click it and press **Q** to stop.

A GPU is recommended. On CPU, each pretrained model takes about 20–25 minutes and fine-tuning about 37 minutes.

---

## 9. Future Improvements

- **More real-world data:** add phone photos with different backgrounds and lighting, so the model handles real markets and not only the lab setup.
- **Better model selection:** when validation accuracy ties, pick the epoch with the lower validation loss.
- **Deeper fine-tuning:** also unfreeze `layer3`.
- **Fine-tune a lighter model:** EfficientNet-B0 (the strongest frozen model, 15 MB) or MobileNetV3 (6 MB), to get high accuracy in a smaller, faster model for phones.
- **Longer training for frozen models:** their curves were still rising at epoch 5.
- **Larger validation set:** for more reliable model comparison.
- **Quantization:** shrink the ONNX model for faster mobile inference.
- **Explainability:** Grad-CAM heatmaps to show which parts of the fruit the model looks at.
- **Mobile app:** wrap the ONNX model in a simple app for buyers and sellers.

---

## Acknowledgments

Built as the final project for **Computer Vision for Developers** — SDAIA Academy.

[SDAIA Academy GitHub](https://github.com/SDAIAAcademy)
