'''
Data generator class to load images and masks in batches for training
'''

from keras.utils import Sequence
from skimage.io import imread
import numpy as np
import json
import cv2

class DataGenerator(Sequence):
    def __init__(self, file_names, image_path, mask_path, batch_size, image_height, image_width, image_channels):
        super().__init__()
        self.filenames = file_names # Image filenames = Mask filenames
        self.image_path = image_path
        self.mask_path = mask_path
        self.batch_size = batch_size # Number of samples processed per batch
        self.image_height = image_height # Height of the patches to be extracted
        self.image_width = image_width # Width of the patches to be extracted
        self.image_channels = image_channels # Number of colour channels

    '''
    Returns the number of batches need to cover the entire dataset
    '''
    def __len__(self):
        return int(np.ceil(len(self.filenames) / self.batch_size))
    
    '''
    Generates a single batch of data
    '''
    def __getitem__(self, index):
        # List of all the filenames to be included in the batch
        indexes = self.filenames[index * self.batch_size:(index + 1) * self.batch_size]

        # Initialises an empty array to hold the batch of images/masks
        X = np.zeros((len(indexes), self.image_height, self.image_width, 1), dtype=np.float32)
        Y = np.zeros((len(indexes), self.image_height, self.image_width, 1), dtype=np.float32)

        RGB_WEIGHTS = [0.2989, 0.5870, 0.1140]  # Weights for converting RGB to grayscale

        # Loads each image and mask in the batch
        for i, filename in enumerate(indexes):
            file = imread(self.image_path + filename + '.png')
            gray_image = np.dot(file[:self.image_height, :self.image_width, :3], RGB_WEIGHTS)
            
            X[i] = np.expand_dims(gray_image, axis=-1) / 255.0 # Normalises the image to [0, 1]

            mask = imread(self.mask_path + filename + '.png')
            mask = mask[:self.image_height, :self.image_width]

            Y[i] = np.expand_dims(mask / 255.0, axis=-1)  # Add a new axis to the mask to make it (512, 512, 1)

        return X, Y

    '''
    Called at the end of each epoch
    SHuffles the filenames to ensure randomness on each epoch
    '''
    def on_epoch_end(self):
        # Shuffle the filenames at the end of each epoch to ensure randomness
        np.random.shuffle(self.filenames)
        return super().on_epoch_end()