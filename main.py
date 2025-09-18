'''
Main script to initialise model and data generator, and run training
'''

import tensorflow as tf
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate
from keras.optimizers import Adam
from keras.losses import BinaryCrossentropy

from skimage.io import imread, imshow
from skimage.transform import resize
from sklearn.model_selection import train_test_split

from data_generator import DataGenerator
from unet_architecture import unet_model

import matplotlib.pyplot as plt
import numpy as np
import os

# Directories that contain training/validation images and masks
TRAIN_IMAGE_DIR = 'data/training_patch_images/'
TRAIN_MASK_DIR = 'data/training_patch_masks/'
VALIDATE_IMAGE_DIR = 'data/validation_patch_images/'
VALIDATE_MASK_DIR = 'data/validation_patch_masks/'

EPOCHS = 10 # Fed into the model training
BATCH_SIZE = 6 # Fed into the data generator

# Fetches all files in the given directory with the specified extension
def get_file_list(directory, extension='.png'):
    file_list = []
    for root, dirs, files in os.walk(directory):
        for filename in files:
            if filename.endswith(extension):
                file_list.append(os.path.splitext(filename)[0])
    return file_list

# Inverse Dice Loss
def dice_loss(y_true, y_pred, smooth=1e-6):
	y_true = tf.cast(y_true, tf.float32)
	y_pred = tf.cast(y_pred, tf.float32)

	y_true_f = tf.reshape(y_true, [-1])
	y_pred_f = tf.reshape(y_pred, [-1])

	intersection = tf.reduce_sum(y_true_f * y_pred_f)
	union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f)

	dice_coeff = (2. * intersection + smooth) / (union + smooth)
	return 1.0 - dice_coeff

# Combined Binary Cross-entropy and Dice Loss - Uses built in BCE from Keras
def bce_dice_loss(y_true, y_pred):
	bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
	dice = dice_loss(y_true, y_pred)
	return bce + dice

# Compile and return a model based on the U-Net architecture
def build_model():
    model = unet_model()
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=bce_dice_loss,
        metrics=[
            tf.keras.metrics.Precision(name="precision", thresholds=0.5),
            tf.keras.metrics.Recall(name="recall", thresholds=0.5)
        ]
    )
    return model

# Runs the training pipeline
if __name__ == "__main__":
    training_file_names = get_file_list(TRAIN_IMAGE_DIR)
    validate_file_names = get_file_list(VALIDATE_IMAGE_DIR)

    print(f"Train Image directory: {TRAIN_IMAGE_DIR} | {len(training_file_names)} patches found")
    print(f"Validation Image directory: {VALIDATE_IMAGE_DIR} | {len(validate_file_names)} patches found")

    # Shuffle the training file names to ensure randomness
    np.random.shuffle(training_file_names)

    print(tf.config.list_physical_devices())

    # Setup data generator
    data_generator = DataGenerator(
        file_names=training_file_names,
        image_path=TRAIN_IMAGE_DIR,
        mask_path=TRAIN_MASK_DIR,
        batch_size=BATCH_SIZE,
        image_height=512,
        image_width=512,
        image_channels=1
    )

    validation_data_generator = DataGenerator(
        file_names=validate_file_names,
        image_path=VALIDATE_IMAGE_DIR,
        mask_path=VALIDATE_MASK_DIR,
        batch_size=BATCH_SIZE,
        image_height=512,
        image_width=512,
        image_channels=1
    )

    unet_instance = build_model()
    unet_instance.summary()
    unet_instance.fit(
        data_generator,
        epochs=EPOCHS,
        validation_data=validation_data_generator
    )

    unet_instance.save('kidney_unet_model.keras')
    print("Model saved as kidney_unet_model.keras")