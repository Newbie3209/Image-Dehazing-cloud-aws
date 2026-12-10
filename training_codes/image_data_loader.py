# @author: hayat
import os
import sys
import torch
import torch.utils.data as data
import numpy as np
from PIL import Image
import glob
import random
import cv2

random.seed(1143)


# def preparing_training_data(hazefree_images_dir, hazeeffected_images_dir):


# 	train_data = []
# 	validation_data = []
	
# 	hazy_data = glob.glob(hazeeffected_images_dir + "*.jpg")

# 	data_holder = {}

# 	for h_image in hazy_data:
# 		h_image = h_image.split("/")[-1]
# 		id_ = h_image.split("_")[0] + "_" + h_image.split("_")[1] + ".jpg"
# 		if id_ in data_holder.keys():
# 			data_holder[id_].append(h_image)
# 		else:
# 			data_holder[id_] = []
# 			data_holder[id_].append(h_image)


# 	train_ids = []
# 	val_ids = []

# 	num_of_ids = len(data_holder.keys())
# 	for i in range(num_of_ids):
# 		if i < num_of_ids*9/10:
# 			train_ids.append(list(data_holder.keys())[i])
# 		else:
# 			val_ids.append(list(data_holder.keys())[i])


# 	for id_ in list(data_holder.keys()):

# 		if id_ in train_ids:
# 			for hazy_image in data_holder[id_]:

# 				train_data.append([hazefree_images_dir + id_, hazeeffected_images_dir + hazy_image])


# 		else:
# 			for hazy_image in data_holder[id_]:

# 				validation_data.append([hazefree_images_dir + id_, hazeeffected_images_dir + hazy_image])



# 	random.shuffle(train_data)
# 	random.shuffle(validation_data)

# 	return train_data, validation_data

def preparing_training_data(hazefree_images_dir, hazyeffected_images_dir):
    """
    Prepares paired list of (hazefree_path, hazy_path) for training and validation.

    Assumes:
        - hazefree_images_dir contains clean GT images (e.g. .../GT)
        - hazyeffected_images_dir contains hazy images (e.g. .../hazy)
        - File names are the same in both folders, e.g. GT/1.jpg <-> hazy/1.jpg
    """

    # Normalize dirs (remove trailing slashes, etc.)
    hazefree_images_dir = os.path.abspath(hazefree_images_dir)
    hazyeffected_images_dir = os.path.abspath(hazyeffected_images_dir)

    # Collect all GT jpgs
    gt_files = [
        f for f in os.listdir(hazefree_images_dir)
        if f.lower().endswith(".jpg")
    ]

    train_data = []
    validation_data = []

    # Build all pairs where both GT and hazy exist
    for fname in gt_files:
        gt_path = os.path.join(hazefree_images_dir, fname)
        hazy_path = os.path.join(hazyeffected_images_dir, fname)

        if os.path.exists(hazy_path):
            train_data.append([gt_path, hazy_path])
        else:
            # Optional: print missing matches for debugging
            print(f"[WARN] No hazy image for {fname}, skipping.")

    # Shuffle and split 90/10
    random.shuffle(train_data)
    num_total = len(train_data)
    if num_total == 0:
        raise RuntimeError(
            f"No image pairs found! "
            f"Check that GT and hazy folders contain .jpg files with matching names.\n"
            f"GT dir: {hazefree_images_dir}\n"
            f"Hazy dir: {hazyeffected_images_dir}"
        )

    split_idx = int(num_total * 0.9)
    validation_data = train_data[split_idx:]
    train_data = train_data[:split_idx]

    print(f"[preparing_training_data] Total pairs: {num_total}")
    print(f"[preparing_training_data] Train pairs: {len(train_data)}, Val pairs: {len(validation_data)}")

    return train_data, validation_data


	

class hazy_data_loader(data.Dataset):

	def __init__(self, hazefree_images_dir, hazeeffected_images_dir, mode='train'):

		self.train_data, self.validation_data = preparing_training_data( hazefree_images_dir, hazeeffected_images_dir)

		if mode == 'train':
			self.data_dict = self.train_data
			print("Number of Training Images:", len(self.train_data))
		else:
			self.data_dict = self.validation_data
			print("Number of Validation Images:", len(self.validation_data))

		

	def __getitem__(self, index):

		hazefree_image_path, hazy_image_path = self.data_dict[index]

		hazefree_image = Image.open(hazefree_image_path)
		hazy_image = Image.open(hazy_image_path)

		hazefree_image = hazefree_image.resize((480,640), Image.Resampling.LANCZOS)
		hazy_image = hazy_image.resize((480,640), Image.Resampling.LANCZOS)

		hazefree_image = (np.asarray(hazefree_image)/255.0) 
		hazy_image = (np.asarray(hazy_image)/255.0) 

		hazefree_image = torch.from_numpy(hazefree_image).float()
		hazy_image = torch.from_numpy(hazy_image).float()

		return hazefree_image.permute(2,0,1), hazy_image.permute(2,0,1)

	def __len__(self):
		return len(self.data_dict)
