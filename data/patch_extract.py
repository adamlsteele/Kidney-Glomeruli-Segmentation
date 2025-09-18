from skimage.io import imread, imshow
import matplotlib.pyplot as plt
import numpy as np
import json
import cv2
import os
import shutil

import albumentations as A

train_transform = A.Compose([
    A.ToGray(p=1.0),
    A.SquareSymmetry(p=1.0),
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
])

PATCH_SIZE = 512 # Size (square) of the patches to be extracted
MAX_RETRIES = 50 # Max number of attempts to find a valid patch within the image bounds
JITTER = PATCH_SIZE // 2 # Max amount of jitter to apply to the patch position

TESTING_SPLIT = 0.1 # Percentage of images to reserve for testing
VALIDATION_SPLIT = 0.1 # Percentage of images to reserve for validation

IMAGE_PATH = "data/images/"
MASK_PATH = "data/masks/"

'''
Generates the patches for the given image
image = image filename (string)
Both image and mask share the same filename but different extensions
'''
def generate_patches(image_name: str, PATCHES_PER_POLYGON=4, MIN_BOUND=0.0, MAX_BOUND=0.3, patch_type="low", PATCH_IMAGE_PATH="data/training_patch_images/", PATCH_MASK_PATH="data/training_patch_masks/"):
    image_width = None
    image_height = None

    # Load image
    image = imread(IMAGE_PATH + image_name + '.tiff')
    image_height, image_width = image.shape[:2]
    print(f"{image_name} | Image dimensions: {image_width}x{image_height}")

    # Load mask polygons from JSON
    mask = None
    with open(MASK_PATH + image_name + '.json') as f:
        mask = json.load(f)

    # Create a mask and fill polygons
    mask_image = np.zeros(image.shape[:2], dtype=np.uint8)
    for poly in mask:
        points = np.array(poly, dtype=np.int32)
        cv2.fillPoly(mask_image, [points], 1)

    '''
    At this point, we now have mask_image and image as numpy arrays
    Next we want to extract patches from both the image and the mask
    '''

    # Targeted patching based on the centroid of each polygon
    for poly in mask:
        points = np.array(poly, dtype=np.int32) # Array of every point

        # Calculate the centroid of the polygon
        sum_x = np.sum(points[:, 0])
        sum_y = np.sum(points[:, 1])
        num_points = points.shape[0]
        centroid_x = int(sum_x / num_points)
        centroid_y = int(sum_y / num_points)

        for i in range(PATCHES_PER_POLYGON):
            for index in range(MAX_RETRIES):
                # Apply random jitter to the centroid position
                offset_x = np.random.randint(-JITTER, JITTER)
                offset_y = np.random.randint(-JITTER, JITTER)

                left = centroid_x - PATCH_SIZE // 2 + offset_x
                top = centroid_y - PATCH_SIZE // 2 + offset_y
                right = left + PATCH_SIZE
                bottom = top + PATCH_SIZE

                image_patch = image[top:bottom, left:right]
                mask_patch = mask_image[top:bottom, left:right]
                
                # Add padding (0s) if the patch is out of bounds
                if image_patch.shape[0] < PATCH_SIZE or image_patch.shape[1] < PATCH_SIZE:
                    pad_bottom = max(0, PATCH_SIZE - image_patch.shape[0])
                    pad_right = max(0, PATCH_SIZE - image_patch.shape[1])
                    image_patch = np.pad(image_patch, ((0, pad_bottom), (0, pad_right), (0, 0)), mode='constant', constant_values=255)
                    mask_patch = np.pad(mask_patch, ((0, pad_bottom), (0, pad_right)), mode='constant')

                if np.sum(mask_patch == 1) > MIN_BOUND * PATCH_SIZE * PATCH_SIZE and np.sum(mask_patch == 1) < MAX_BOUND * PATCH_SIZE * PATCH_SIZE:
                    # Save the patches to disk for inspection
                    patch_filename = f"{image_name}_patch_poly_{centroid_x}_{centroid_y}_{i}_{patch_type}.png"

                    # APPLY AUGMENTATIONS
                    augmented = train_transform(image=image_patch, mask=mask_patch)
                    image_patch = augmented['image']
                    mask_patch = augmented['mask']

                    cv2.imwrite(PATCH_IMAGE_PATH + patch_filename, cv2.cvtColor(image_patch, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(PATCH_MASK_PATH + patch_filename, mask_patch * 255)
                    break
                else:
                    if index == MAX_RETRIES - 1:
                        pass

def generate_random_patches(image_name: str, PATCHES_PER_IMAGE=5, PATCH_IMAGE_PATH="data/training_patch_images/", PATCH_MASK_PATH="data/training_patch_masks/"):
    image_width = None
    image_height = None

    # Load image
    image = imread(IMAGE_PATH + image_name + '.tiff')
    image_height, image_width = image.shape[:2]
    print(f"{image_name} | Image dimensions: {image_width}x{image_height}")

    # Load mask polygons from JSON
    mask = None
    with open(MASK_PATH + image_name + '.json') as f:
        mask = json.load(f)

    # Create a mask and fill polygons
    mask_image = np.zeros(image.shape[:2], dtype=np.uint8)
    for poly in mask:
        points = np.array(poly, dtype=np.int32)
        cv2.fillPoly(mask_image, [points], 1)

    '''
    At this point, we now have mask_image and image as numpy arrays
    Next we want to extract patches from both the image and the mask
    '''

    for i in range(PATCHES_PER_IMAGE):
        max_left = max(0, image_width - PATCH_SIZE)
        max_top = max(0, image_height - PATCH_SIZE)

        left = np.random.randint(0, max_left + 1)
        top = np.random.randint(0, max_top + 1)
        right = left + PATCH_SIZE
        bottom = top + PATCH_SIZE


        image_patch = image[top:bottom, left:right]
        mask_patch = mask_image[top:bottom, left:right]

        # APPLY AUGMENTATIONS
        augmented = train_transform(image=image_patch, mask=mask_patch)
        image_patch = augmented['image']
        mask_patch = augmented['mask']

        patch_filename = f"{image_name}_patch_random_{i}.png"
        cv2.imwrite(PATCH_IMAGE_PATH + patch_filename, cv2.cvtColor(image_patch, cv2.COLOR_RGB2BGR))
        cv2.imwrite(PATCH_MASK_PATH + patch_filename, mask_patch * 255)

if __name__ == "__main__":
    # Clear directories (training patches)
    shutil.rmtree("data/training_patch_images/", ignore_errors=True)
    shutil.rmtree("data/training_patch_masks/", ignore_errors=True)
    os.makedirs("data/training_patch_images/", exist_ok=True)
    os.makedirs("data/training_patch_masks/", exist_ok=True)

    # Clear directories (testing patches)
    shutil.rmtree("data/testing_patch_images/", ignore_errors=True)
    shutil.rmtree("data/testing_patch_masks/", ignore_errors=True)
    os.makedirs("data/testing_patch_images/", exist_ok=True)
    os.makedirs("data/testing_patch_masks/", exist_ok=True)

    # Clear directories (validation patches)
    shutil.rmtree("data/validation_patch_images/", ignore_errors=True)
    shutil.rmtree("data/validation_patch_masks/", ignore_errors=True)
    os.makedirs("data/validation_patch_images/", exist_ok=True)
    os.makedirs("data/validation_patch_masks/", exist_ok=True)

    # Specifically contains the list of files to generate patches for kidney cross sections
    with open("data/KidneyFiles.csv", encoding="utf-8-sig") as f:
        image_names = []
        for line in f:
            image_names.append(line.strip())

    # Split the image names into training, testing, and validation sets
    num_images = len(image_names)
    num_testing = int(num_images * TESTING_SPLIT)
    num_validation = int(num_images * VALIDATION_SPLIT)
    num_training = num_images - num_testing - num_validation

    print(f"Total images: {num_images} | Training: {num_training} | Testing: {num_testing} | Validation: {num_validation}")

    training_images = image_names[:num_training]
    testing_images = image_names[num_training:num_training + num_testing]
    validation_images = image_names[num_training + num_testing:]

    # Varying levels of patching to ensure a good distribution of mask coverage
    for image_name in training_images:
        generate_patches(image_name, PATCHES_PER_POLYGON=40, MIN_BOUND=0.5, MAX_BOUND=1.0, patch_type="high", PATCH_IMAGE_PATH="data/training_patch_images/", PATCH_MASK_PATH="data/training_patch_masks/")
        generate_patches(image_name, PATCHES_PER_POLYGON=20, MIN_BOUND=0.3, MAX_BOUND=0.7, patch_type="medium", PATCH_IMAGE_PATH="data/training_patch_images/", PATCH_MASK_PATH="data/training_patch_masks/")
        generate_patches(image_name, PATCHES_PER_POLYGON=2, MIN_BOUND=0.0, MAX_BOUND=0.3, patch_type="low", PATCH_IMAGE_PATH="data/training_patch_images/", PATCH_MASK_PATH="data/training_patch_masks/")
        #generate_random_patches(image_name, PATCHES_PER_IMAGE=1, PATCH_IMAGE_PATH="data/training_patch_images/", PATCH_MASK_PATH="data/training_patch_masks/")

    for image_name in testing_images:
        generate_patches(image_name, PATCHES_PER_POLYGON=40, MIN_BOUND=0.5, MAX_BOUND=1.0, patch_type="high", PATCH_IMAGE_PATH="data/testing_patch_images/", PATCH_MASK_PATH="data/testing_patch_masks/")
        generate_patches(image_name, PATCHES_PER_POLYGON=20, MIN_BOUND=0.3, MAX_BOUND=0.7, patch_type="medium", PATCH_IMAGE_PATH="data/testing_patch_images/", PATCH_MASK_PATH="data/testing_patch_masks/")
        generate_patches(image_name, PATCHES_PER_POLYGON=2, MIN_BOUND=0.0, MAX_BOUND=0.3, patch_type="low", PATCH_IMAGE_PATH="data/testing_patch_images/", PATCH_MASK_PATH="data/testing_patch_masks/")
        #generate_random_patches(image_name, PATCHES_PER_IMAGE=1, PATCH_IMAGE_PATH="data/testing_patch_images/", PATCH_MASK_PATH="data/testing_patch_masks/")

    for image_name in validation_images:
        generate_patches(image_name, PATCHES_PER_POLYGON=40, MIN_BOUND=0.5, MAX_BOUND=1.0, patch_type="high", PATCH_IMAGE_PATH="data/validation_patch_images/", PATCH_MASK_PATH="data/validation_patch_masks/")
        generate_patches(image_name, PATCHES_PER_POLYGON=20, MIN_BOUND=0.3, MAX_BOUND=0.7, patch_type="medium", PATCH_IMAGE_PATH="data/validation_patch_images/", PATCH_MASK_PATH="data/validation_patch_masks/")
        generate_patches(image_name, PATCHES_PER_POLYGON=2, MIN_BOUND=0.0, MAX_BOUND=0.3, patch_type="low", PATCH_IMAGE_PATH="data/validation_patch_images/", PATCH_MASK_PATH="data/validation_patch_masks/")
        #generate_random_patches(image_name, PATCHES_PER_IMAGE=1, PATCH_IMAGE_PATH="data/validation_patch_images/", PATCH_MASK_PATH="data/validation_patch_masks/")
