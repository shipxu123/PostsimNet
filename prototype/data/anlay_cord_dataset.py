
import os 
import glob

import numpy as np
from matplotlib import cm
import matplotlib.pyplot as plt

import torch
from tqdm import tqdm

import prototype.data.extract_place.parser as parser
import prototype.data.extract_place.placement_ds as ds
import prototype.data.extract_place.geometry as geo

import math
import pdb

def export_grayscale_image(img, img_size, filename):
    img_np = np.reshape(img, [img_size, img_size, 1])
    plt.imsave(filename, img, cmap = cm.gray, vmin=0, vmax=4)

class Extractor(object):
    def __init__(self):
        self._db = ds.Database()
        self._image_size = 64 # _image_size * _image_size outputs

    def parse(self, pfile, ffile, cfile, jfile, jchan=None):
        parse = parser.Parser(self._db)
        parse.parse_dot_pin_file(pfile)
        parse.parse_place_result_final(ffile)
        parse.parse_connection(cfile)
        parse.parse_device_type(jfile)
        if jchan:
            parse.parse_device_channel(jchan)
        self._db.initialize()

    def export_device_channel_placement(self, device_channel):
        """
        @brief export device placements with given device_channel into images, device type automatically embeded
        @param device_channel: the channel to export
        """
        x_cords = []
        y_cords = []
        values  = []

        for dev_idx in range(0, self._db.num_devices()):
            device = self._db.device_idx(dev_idx)
            if not device_channel in device.device_channel():
                continue
            xl_px = self._db.circuit().pixel_x(device.x_lo()) 
            yl_px = self._db.circuit().pixel_y(device.y_lo())
            xh_px = self._db.circuit().pixel_x(device.x_hi())
            yh_px = self._db.circuit().pixel_y(device.y_hi())
            x_cords.append([torch.Tensor([xl_px]), torch.Tensor([xh_px])])
            y_cords.append([torch.Tensor([yl_px]), torch.Tensor([yh_px])])
            values.append(device.device_type())

        return [x_cords, y_cords, values]

    def export_connect_net_bbox(self):
        """
        @brief try to catch the connectivity information into images
        @param filename: the file name of the output images
        """
        x_cords = []
        y_cords = []
        values  = []

        for net_idx in range(0, self._db.num_nets()):
            #print("Net ", net_idx)
            net = self._db.net_idx(net_idx)
            bbox = geo.Rect()
            for pin_idx in net.pin_list():
                pin = self._db.pin_idx(pin_idx)
                #print(pin.rect().to_str())
                bbox.union(pin.rect())
            #print("BBOX: ", bbox.to_str())
            xl_px = self._db.circuit().pixel_x(bbox.x_lo())
            yl_px = self._db.circuit().pixel_y(bbox.y_lo())
            xh_px = self._db.circuit().pixel_x(bbox.x_hi())
            yh_px = self._db.circuit().pixel_y(bbox.y_hi())

            x_cords.append([torch.Tensor([xl_px]), torch.Tensor([xh_px])])
            y_cords.append([torch.Tensor([yl_px]), torch.Tensor([yh_px])])
            values.append(1)

        return [x_cords, y_cords, values]

def extract_feature_channel(filedir, jfile, jchan=None):
    """
    Export different channels based on subcircuit encodings, device type automatically embedded in intensity
    @param filedir: to design layout folder
    @param jfile: device type json file 
    @param jchan: device channel json file
    """
    ex = Extractor()
    pfile = filedir + '/place.pin'
    ffile = filedir + '/place.result'
    cfile = filedir + '/place.connection'
    ex.parse(pfile, ffile, cfile, jfile, jchan)

    fisrt_stage_cords = ex.export_device_channel_placement(1)
    other_stage_cords = ex.export_device_channel_placement(2)
    fb_cords          = ex.export_device_channel_placement(3)
    cmfb_cords        = ex.export_device_channel_placement(4)
    bias_cords        = ex.export_device_channel_placement(5)
    nets_cords        = ex.export_connect_net_bbox()

    return fisrt_stage_cords, other_stage_cords, fb_cords, cmfb_cords, bias_cords, nets_cords

def extract_features(filedir, jfile, jchan):
    print("Read Cordinate from datas")
    cords = list()
    for i in range(6):
        cords.append(list())

    first_stage_cords, other_stage_cords, fb_cords, cmfb_cords, bias_cords, nets_cords = extract_feature_channel(filedir,
                                                                jfile, jchan)
    cords[0].append(first_stage_cords)
    cords[1].append(other_stage_cords)
    cords[2].append(fb_cords)
    cords[3].append(cmfb_cords)
    cords[4].append(bias_cords)
    cords[5].append(nets_cords)

    return cords

class AnlayCordClsDataset(object):
    def __init__(self,
                root_dir,
                path_to_jfile,
                path_to_jchan,
                image_size=64,
                label = 'Offset_Voltage',
                perc = 75,
                balance = True):

        self.root_dir = root_dir
        self.path_to_jfile = path_to_jfile
        self.path_to_jchan = path_to_jchan


        self.label    = label
        self.perc     = perc
        self.balance  = balance

        self.image_size = image_size

        if os.path.exists("./data/data.pt"):
            data_state = torch.load("./data/data_state.pt")
            self.images = data_state["images"]
            self.labels = data_state["labels"]
        else:
            self.loadData()
            data_state = {"images": self.images, "labels": self.labels}
            torch.save(data_state, "./data/data_state.pt")
            # torch.save(self.images, "./data/images.pt")
            # torch.save(self.labels, "./data/labels.pt")


    def getPerf(self, perfFile):
        performance = None
        with open(perfFile) as pf:
            for line in pf:
                split = line.split("=")
                if split[0] == self.label:
                    performance = float(split[1])
                    break
        print(perfFile)
        assert performance, "Performance metric invalid"
        if self.label == 'Offset_Voltage':
            performance = abs(performance)
        return performance

    def loadData(self):
        fileList = glob.glob(self.root_dir + '/*')
        N = len(fileList)
        # Obtain performance
        self.perf = list()
        self.labels = list()
        self.dataIdx = list()
        print("Loading performance from design", self.root_dir)
        for path in tqdm(fileList):
            perfFile = path + '/performance.txt'
            self.perf.append(self.getPerf(perfFile))
        assert len(self.perf) == N, "Performance read error, length does not match"
        # Calculated critical performance 
        self.pos = self.perc
        self.neg = 100 - self.pos
        self.pos_crit = np.percentile(self.perf, self.pos)
        self.neg_crit = np.percentile(self.perf, self.neg)
        print("Labeling Data")
        for i, perf in enumerate(tqdm(self.perf)):
            # Boolean indicate if data saved
            save = True
            if self.balance:
                if self.pos < 50:
                    if perf <= self.pos_crit:
                        label = 1
                    elif perf >= self.neg_crit:
                        label = 0
                    else:
                        save = False
                else:
                    if perf <= self.neg_crit:
                        label = 0
                    elif perf >= self.pos_crit:
                        label = 1
                    else:
                        save = False
            else:
                if self.pos < 50:
                    label = int(perf <= self.pos_crit)
                else:
                    label = int(perf > self.pos_crit)
            if save:
                self.labels.append(label)
                self.dataIdx.append(i)
        N = len(self.labels)
        assert len(self.dataIdx) == N, "Balanced data, unmatched performance length"
        self.labels = np.array(self.labels)
        # .reshape((N, 1))
        # self.label = torch.Tensor(self.labels[:4]).reshape()

        # Read all image files in path
        index = 0
        print("Read Cordinate from datas")
        cords = list()
        for i in range(6):
            cords.append(list())

        for i in tqdm(self.dataIdx):
            path = fileList[i]
            print(path)

            first_stage_cords, other_stage_cords, fb_cords, cmfb_cords, bias_cords, nets_cords = extract_feature_channel(path, \
                                                                        self.path_to_jfile, self.path_to_jchan)
            cords[0].append(first_stage_cords)
            cords[1].append(other_stage_cords)
            cords[2].append(fb_cords)
            cords[3].append(cmfb_cords)
            cords[4].append(bias_cords)
            cords[5].append(nets_cords)
            index += 1
        self.cords = cords
        assert index == N, "Read images not matched"

        images = []
        for i in tqdm(range(N)):
            image = self.cords_to_image(i)
            images.append(image)
        self.images = images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

    # use density funtion
    def cords_to_image(self, idx):
        img = torch.zeros((6, self.image_size, self.image_size))
        x_cord_matrix = []
        y_cord_matrix = []

        for i in range(0, 64):
            for j in range(0, 64):
                x_cord_matrix.append(i)
                y_cord_matrix.append(j)

        Cord_X = torch.tensor(x_cord_matrix).reshape(self.image_size, self.image_size)
        Cord_Y = torch.tensor(y_cord_matrix).reshape(self.image_size, self.image_size)

        for i in range(6):
            cords = self.cords[i]
            for j in range(len(cords)):
                x_cords, y_cords, values = cords[j]
                for [x_l, x_h], [y_l, y_h], value in zip(x_cords, y_cords, values):
                    # value.cuda()
                    F_X = 1.0 /((1 + torch.exp(-(Cord_X - x_l))) * (1+ torch.exp(-(x_h - Cord_X))) )
                    F_Y = 1.0 /((1 + torch.exp(-(Cord_Y - y_l))) * (1+ torch.exp(-(y_h - Cord_Y))))
                    F = F_X * F_Y
                    img[i, :, :] += F * value
        return img


    # def density_map_cpu(image, x_l, x_h, y_l, y_h, value):
        # for 

    # def density_map_gpu():

    # def cords_to_image_cpu(self, idx):
    #     img = torch.zeros((6, self.image_size, self.image_size))
    #     x_cord_matrix = []
    #     y_cord_matrix = []

    #     for i in range(0, 64):
    #         for j in range(0, 64):
    #             x_cord_matrix.append(i)
    #             y_cord_matrix.append(j)

    #     Cord_X = torch.tensor(x_cord_matrix).reshape(self.image_size, self.image_size)
    #     Cord_Y = torch.tensor(y_cord_matrix).reshape(self.image_size, self.image_size)

    #     for i in range(6):
    #         cords = self.cords[i]
    #         for j in range(len(cords)):
    #             x_cords, y_cords, values = cords[j]
    #             for [x_l, x_h], [y_l, y_h], value in zip(x_cords, y_cords, values):
    #                 for m in range(x_l.int().item(), x_h.int().item()):
    #                     for n in range(y_l.int().item(), y_h.int().item()):
    #                         f_x = 1.0 / ((1 + math.exp(-(m - x_l))) * (1 + math.exp(-(m - i))))
    #                         f_y = 1.0 / ((1 + math.exp(-(n - y_l))) * (1 + math.exp(-(n - j))))
    #                         img[i, :, :] += value * f_x * f_y
    #     return img
