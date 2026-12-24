# -Brain-Tumor-Detection-using-ML
This project focuses on diagnosing brain tumors using small convolutional neural networks (CNNs), InceptionV3 and EfficientNetB1. The models are trained on a diverse dataset containing images of gliomas, meningiomas, pituitary tumors, and normal brain scans. The goal was to learn how these models compare on image classification.

Test accuracy, from the saved notebook outputs:

| Model | Test accuracy | Notebook |
|---|---|---|
| Small CNN | 94.5% | `brain-tumor-detection-using-cnn-inception-.ipynb` |
| Deeper CNN | 91.2% | `brain-tumer-classification-acc-93.ipynb` |
| InceptionV3, last layers retrained | 87% | `brain-tumor-detection-using-cnn-inception-.ipynb` |
| EfficientNetB1 | no saved output | `brain-tumor-mri1.ipynb` |

**Correction, December 2026.** This page used to say 98% for the CNN and 97% for VGG-16. The 98% was
training accuracy, and no notebook here trains a VGG-16, so both claims are withdrawn.

These are image-level scores on a public Kaggle set. The splits were not checked for repeated
images or for several slices from one patient, so accuracy on new patients could be lower. The
`acc-93` notebook also used the test folder as its validation data.
