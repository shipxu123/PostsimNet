import os
import json
import os.path as osp
import numpy as np

import torch
import imageio

from .base_dataset import BaseDataset

import pdb

class PostsimClsDataset(BaseDataset):
    """
    Custom Dataset for Post-simulation Classification Task.
    Arguments:
        - root_dir (:obj:`str`): root directory of dataset
        - transform (list of ``Transform`` objects): list of transforms
        - evaluator (:obj:`Evaluator`): evaluate to get metrics
    """
    def __init__(self,
                root_dir,
                label='Offset Voltage',
                prec=50,
                transform=None,
                evaluator=None):

        self.root_dir = root_dir
        self.image_dir = osp.join(self.root_dir, "images")
        self.gt_dir = osp.join(self.root_dir, "gt")
        assert(osp.exists(self.image_dir), f"{self.image_dir} no exist")
        assert(osp.exists(self.gt_dir), f"{self.gt_dir} no exist")

        self.label = label
        # Pruned Label percentile, will always be the majority label
        # if > 50 then prune from 0
        # if < 50 then prun to 100
        self.perc = prec

        self.features = []
        self.labels = []

        self.read_dataset()
        super(PostsimClsDataset, self).__init__(root_dir=root_dir,
                                            transform=transform,
                                            evaluator=evaluator)

    def getPerf(self, perfFile):
        performance = None
        with open(perfFile) as pf:
            for line in pf:
                split = line.split("=")
                if split[0].strip() == self.label:
                    performance = float(split[1])
                    break
        assert performance, "Performance metric invalid"
        if self.label == 'Offset Voltage':
            performance = abs(performance)
        return performance

    def read_dataset(self):
        self.filelist = sorted(os.listdir(self.image_dir))
        N = len(self.filelist)
        self.gt_filelist = sorted(os.listdir(self.gt_dir))
        N_gt = len(self.gt_filelist)
        assert(N == N_gt)

        # Obtain performance
        self.perf = list()
        self.labels = list()
        self.dataIdx = list()

        print("Read data from post-sim results")
        for path in self.gt_filelist:
            perfFile = osp.join(self.gt_dir, path)
            self.perf.append(self.getPerf(perfFile))

        assert len(self.perf) == N, "Performance read error, length does not match"

        # Calculated critical performance 
        self.pos = self.perc
        self.neg = 100 - self.pos
        self.pos_crit = np.percentile(self.perf, self.pos)
        self.neg_crit = np.percentile(self.perf, self.neg)

        for i, perf in enumerate(self.perf):
            if self.pos < 50:
                label = int(perf <= self.pos_crit)
            else:
                label = int(perf > self.pos_crit)

            self.labels.append(label)
            self.dataIdx.append(i)


        # Read all image files in path
        self.images = []

        index = 0

        print("Compressing images to channels")
        for i in self.dataIdx:
            path = osp.join(self.image_dir, self.filelist[i])
            # path = "/research/d5/gds/pxu22/codes/PostsimNet-bk/workspace/dataset/ota1_dataset_small/images/" + filelist[i]
            # image = imageio.imread(path)
            image = imageio.imread(path, as_gray=True, pilmode="L")
            H, W = image.shape[0], image.shape[1]
            image = image.reshape(1, H, W)
            self.images.append(image)
            index += 1
        assert index == N, "Read images not matched"

    def __len__(self):
        return len(self.filelist)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

    def tensor2numpy(self, x):
        if x is None:
            return x
        if torch.is_tensor(x):
            return x.cpu().numpy()
        if isinstance(x, list):
            x = [_.cpu().numpy() if torch.is_tensor(_) else _ for _ in x]
        return x

    def dump(self, writer, output):
        filename = output['filename']
        prediction = self.tensor2numpy(output['prediction'])
        score = self.tensor2numpy(output['score'])
        label = self.tensor2numpy(output['label'])
        for _idx in range(len(filename)):
            res = {
                'filename': filename[_idx],
                'prediction': int(prediction[_idx]),
                'score': [float('%.8f' % s) for s in score[_idx]],
                'label': int(label[_idx])
            }
            writer.write(json.dumps(res, ensure_ascii=False) + '\n')
        writer.flush()