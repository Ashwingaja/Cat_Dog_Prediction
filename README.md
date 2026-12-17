# Cat or Dog? Image Prediction

The Gradio app uses a TensorFlow model to classify photos as cats or dogs. Open **PowerShell in the folder containing this README** to run the commands below.

DATASET LINK - https://drive.google.com/drive/folders/1xihNlM57VoNhxekIU22lEuo0MBIxyexF?usp=sharing

## 1. Project structure

Keep `Dataset/` and the inner `cats_and_dogs_filtered/` folder side by side. The scripts locate the images relative to their own files.

```text
cats_and_dogs_filtered/              # Repository root
├── README.md
├── .venv/                           # Local Python environment
├── cats_and_dogs_filtered/
│   ├── app.py                       # Launches Gradio
│   ├── train_cnn.py                 # Defines paths and trains the model
│   ├── vectorize.py                 # Lists and counts entries in Dataset/train/dogs/
│   ├── requirements.txt             # Python dependencies
│   ├── cat_dog_cnn.keras            # Default model loaded by the app
│   └── cat_dog_cnn_retrained.keras  # Optional checkpoint from a separate run
└── Dataset/
    ├── train/
    │   ├── cats/                    # Cat training images
    │   └── dogs/                    # Dog training images
    └── validation/
        ├── cats/
        │   └── cat.2002.jpg         # Cat sample shown in the app
        └── dogs/
            └── dog.2004.jpg         # Dog sample shown in the app
```

## 2. Set up Python

This project was tested with Python 3.13 on Windows. For a fresh checkout, create a virtual environment and install the dependencies once.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\cats_and_dogs_filtered\requirements.txt
```

**Already have `cat_dog_cnn.keras`?** You can [skip training and run the app](#4-run-the-app) after setup.

## 3. Train the model

Put training photos in `Dataset/train/cats/` and `Dataset/train/dogs/`. Put separate photos in `Dataset/validation/cats/` and `Dataset/validation/dogs/` to evaluate the model. Each folder needs at least one image.

The folder name determines the label. Different photos can share a filename across folders. Keep each photo in a single class and split so it receives one label and validation tests the model on unseen photos. Training reads the images directly, so `vectorize.py` is optional.

**Training replaces `cats_and_dogs_filtered/cat_dog_cnn.keras`.** Make a copy first if you want to keep the existing model.

```powershell
.\.venv\Scripts\python.exe .\cats_and_dogs_filtered\train_cnn.py
```

The script resizes images to 96 × 96 pixels and trains a convolutional neural network for up to 15 epochs. It saves the model with the lowest validation loss and stops early if that loss does not improve for four consecutive epochs.

## 4. Run the app

At startup, `app.py` loads `cats_and_dogs_filtered/cat_dog_cnn.keras` and reads the two sample images shown in the tree from `Dataset/validation/`. If you replace the samples, update their filenames in `gr.Examples` in `app.py`.

```powershell
.\.venv\Scripts\python.exe .\cats_and_dogs_filtered\app.py
```

Keep PowerShell open while using the app. Press **Ctrl+C** in that terminal to stop the server. Restart the app after training to load the updated model.

### Make a prediction

1. Open the local URL printed by Gradio, usually [http://127.0.0.1:7860](http://127.0.0.1:7860/).
2. Upload a photo under **Photo** or click a cat or dog image under **Try a sample**.
3. Check **Prediction**. The app automatically shows scores for **Cat** and **Dog**. The higher score is the model's prediction.
