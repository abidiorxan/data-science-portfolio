# 04 - Facial Emotion Recognition (CNN + RNN + ANN)

Sort face photos into 7 emotions from 48x48 grayscale images, using one network that chains three different parts together: a CNN for the image features, an RNN (LSTM or GRU) over those features, and a dense ANN to make the final call.

| | |
|---|---|
| Type | Image classification (multi-class) |
| Classes | 7 facial expressions |
| Input | 48x48 grayscale face images |
| Data | 682 train / 299 test images, sorted into `train/` and `test/` folders by emotion (FER-style layout) |
| Notebook | `facial_emotion_recognition.ipynb` |

## The idea: CNN to RNN to ANN

Most emotion models stop at a CNN. I stacked all three on purpose, mainly to practice wiring them together correctly. The tricky part is reshaping the CNN output before it goes into the RNN.

```
Input 48x48x1
   |
   v   CNN  - pull out image features
Conv2D -> MaxPool2D -> SpatialDropout2D
Conv2D -> MaxPool2D -> SpatialDropout2D
   |
   v   bridge - flatten the feature map into a sequence
Flatten -> Reshape (h, w*c)
   |
   v   RNN  - read the feature map as a sequence
LSTM  or  GRU -> Dropout
   |
   v   ANN  - classification head
Dense -> Dropout -> Dense -> Dropout
   |
   v
Dense(7, softmax)
```

## Training and tuning

- Data: `ImageDataGenerator` with rescaling and augmentation, reading images straight from the `train/` and `test/` folders.
- Loss and metric: categorical crossentropy, accuracy.
- Gradient clipping (`clipvalue = 1.0`) on every optimizer. This keeps training stable when an RNN sits on top of a CNN.
- Optuna tuning over: number of filters per conv block, kernel and pool size, dropout rates, RNN type (LSTM vs GRU) and size, dense layer sizes and dropouts, optimizer (Adam / SGD / RMSprop / Adagrad), learning rate, and batch size.
- The best setup is then trained for longer and evaluated.

## Results

| Split | Accuracy |
|-------|:--------:|
| Train | ~90.0% |
| Test | ~92.3% |

High accuracy across all 7 classes. The dataset is small and clean, so the number is on the high side. The real point of this project is the architecture work (getting the CNN-to-RNN handoff right) and tuning a mixed network with Optuna.

## What I practiced

Computer vision with Keras, CNN feature extraction, mixing a CNN with an RNN (and the reshape between them), LSTM vs GRU, image augmentation, gradient clipping for stable training, tuning a deep network with Optuna, and multi-class evaluation.

## How to run

1. Put the image data under `data/face_expression_data/` with `train/` and `test/` subfolders, each holding one folder per emotion (the FER-style layout the notebook expects).
2. Run the notebook from start to finish. It runs fine on CPU for this small dataset.

The image data is not included in the repo.
