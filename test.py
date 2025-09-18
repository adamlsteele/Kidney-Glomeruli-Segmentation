import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from keras.models import Model, load_model

import os
from skimage.io import imread, imshow



def dice_loss(y_true, y_pred, smooth=1e-6):
	y_true = tf.cast(y_true, tf.float32)
	y_pred = tf.cast(y_pred, tf.float32)

	y_true_f = tf.reshape(y_true, [-1])
	y_pred_f = tf.reshape(y_pred, [-1])

	intersection = tf.reduce_sum(y_true_f * y_pred_f)
	union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f)

	dice_coeff = (2. * intersection + smooth) / (union + smooth)
	return 1.0 - dice_coeff

def bce_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce)

def bce_dice_loss(y_true, y_pred):
	"""
	Binary Crossentropy + Dice Loss
	"""
	bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
	dice = dice_loss(y_true, y_pred)
	return tf.reduce_mean(bce + dice)  # Reduce to a single scalar value

# Load model
model = load_model('kidney_unet_model.keras', custom_objects={'bce_dice_loss': bce_dice_loss})

# Print model precision
model.summary()

if __name__ == "__main__":
    listOfTests = os.listdir('data/testing_patch_images/')
    for testFile in listOfTests:
        test_image = imread('data/testing_patch_images/' + testFile)
        grey_image = np.dot(test_image[:512, :512, :3], [0.2989, 0.5870, 0.1140])

        input_image = np.expand_dims(np.expand_dims(grey_image, axis=-1), axis=0) / 255.0
        
        prediction = model.predict(input_image)
        predicted_mask = (prediction[0, :, :, 0] > 0.5).astype(np.float32)
        actual_mask = imread('data/testing_patch_masks/' + testFile)
        actual_mask = (actual_mask > 1).astype(np.float32)

        dice_loss_score = dice_loss(actual_mask, predicted_mask)
        bce_loss_score = bce_loss(actual_mask, predicted_mask)
        total_loss_score = bce_dice_loss(actual_mask, predicted_mask)
        print(f"Dice Score for {testFile}: {dice_loss_score}")
        print(f"BCE Loss for {testFile}: {bce_loss_score}")
        print(f"Total Loss for {testFile}: {total_loss_score}")

        # Show image, actual mask, predicted mask, and overlay
        plt.figure(figsize=(12, 8))
        plt.subplot(1, 4, 1)
        plt.title('Input Image')
        plt.imshow(grey_image, cmap='gray')
        plt.axis('off')
        plt.subplot(1, 4, 2)
        plt.title('Actual Mask')
        plt.imshow(actual_mask, cmap='gray')
        plt.axis('off')
        plt.subplot(1, 4, 3)
        plt.title('Predicted Mask')
        plt.imshow(predicted_mask, cmap='gray')
        plt.axis('off')
        plt.subplot(1, 4, 4)
        plt.title('Overlay')
        plt.imshow(grey_image, cmap='gray')
        plt.imshow(predicted_mask, cmap='jet', alpha=0.5)  #
        plt.axis('off')
        plt.suptitle(f"Dice: {dice_loss_score:.4f}, BCE: {bce_loss_score:.4f}, Total: {total_loss_score:.4f}")
        plt.show()