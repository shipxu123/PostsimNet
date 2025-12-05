import numpy as np
from tqdm import tqdm
import h5py
# from util import cordinate_img

import torch
from .base_dataset import BaseDataset

import pdb

def cordinate_img(img):
    # img shape (dim, dim, chan)
    new_img_x = np.zeros((img.shape))
    new_img_y = np.zeros((img.shape))
    for x,y,c in list(zip(*np.where(img > 0))):
        new_img_x[x,y,c] = x + 1
        new_img_y[x,y,c] = y + 1
    return new_img_x, new_img_y

class PretrainedAnlayClsDataset(object):
    def __init__(self,
                root_dir,
                group_names=['OTA3_Offset_Voltage_True'],
                alpha = 0.8,
                no_feat=True):
        self.file = h5py.File(root_dir, 'a')

        self.alpha = alpha

        self.groups = []
        self.images = []
        self.labels = []

        for group_name in group_names:
            group = self.file[group_name]
            image = np.array(group['images'])
            label = np.array(group['meta'])

            self.groups.append(group)
            self.images.append(image)
            self.labels.append(label)

        self.images = np.concatenate(self.images, axis=0)
        self.labels = np.concatenate(self.labels, axis=0)

        if no_feat:
            self.nofeat()
        else:
            self.feat()
        self.file.close()

    def __del__(self):
        self.file.close()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    def nofeat(self):
        # Only contain nets and compacted layout
        # Data shape (N, 64, 64, 2)
        # Channel 0: net.png
        # Channel 1: entire layout
        # The model should be cnn.nofeat_2D or cnn.nofeat_3D
        N = self.images.shape[0]
        self.data = np.zeros((N, 64, 64, 2))
        self.data[:,:,:,0] = self.images[:,:,:,0] 
        self.data[:,:,:,1] = np.sum(self.images[:,:,:,1:6], axis=3).astype(float)

    def feat(self):
        # This include all features: deviceType, seperate Channels and coordinate embeddings
        # Data shape (N, 64, 64, 18)
        # Channel 0-2: net.png with coordinate channels
        # Channel 3-5: first_stage.png with coordinate channels
        # etc..
        # The model should be cnn.feat_2D or cnn.feat_3D
        N = self.images.shape[0]
        self.data = np.zeros((N, 64, 64, 18))
        if 'images_coord' in self.group:
            print("Found coordinate embedded")
            self.image_coord = np.array(self.group['images_coord'])
        else:
            self.embedCoord()
        self.data = self.image_coord
 
    def embedCoord(self):
    # Apply coordinate channel embeddings to every channel
    # Resulting shape (N, 64, 64, 18)
        print("Embedding coordinate channels")
        N = len(self.label)
        self.image_coord = np.zeros((N, 64, 64, 18))
        for i in tqdm(range(N)):
            curr_img = self.image[i,:,:,:]
            self.image_coord[i,:,:,0:18:3] = curr_img
            self.image_coord[i,:,:,1:18:3], self.image_coord[i,:,:,2:18:3] = cordinate_img(curr_img)
        dataset_embed = self.group.create_dataset("images_coord", self.image_coord.shape, h5py.h5t.STD_U8BE, data=self.image_coord, compression="gzip")

