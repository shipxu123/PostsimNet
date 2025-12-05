import os
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from loc2bin import loc2bin
import numpy as np
from math import floor
from PIL import Image as im
from matplotlib import cm
import subprocess

nmos_set = {"nmos", "nch", "nch_na", "nch_mac", "nch_lvt", "nch_lvt_mac", "nch_25_mac", "nch_na25_mac", "nch_hvt_mac", "nch_25ud18_mac"}
pmos_set = {"pmos", "pch", "pch_mac", "pch_lvt", "pch_lvt_mac", "pch_25_mac", "pch_na25_mac", "pch_hvt_mac", "pch_25ud18_mac", "pch_hvt"}
capacitor_set = {"cfmom", "cfmom_2t"}
resistor_set = {"rppoly", "rppoly_m", "rppolywo_m", "rppolywo"}

class Layout(object):
    def __init__(self):
        self.devices = {}
        self.nets = {}
        self.xLo = 999999
        self.yLo = 999999
        self.xHi = -1
        self.yHi = -1
        self.no = -1
    
    def add_device(self, device):
        self.devices[device.name] = device
        self.set_boundary(device)
    
    def set_boundary(self,device):
        self.xLo = min(self.xLo, device.x)
        self.yLo = min(self.yLo, device.y)
        self.xHi = max(self.xHi, device.x + device.width)
        self.yHi = max(self.yHi, device.y + device.height)
    
    def add_net(self, net):
        self.nets[net.name] = net

class Device(object):
    def __init__(self,name, x_offset, y_offset, xLo,yLo,xHi,yHi,refName):
        self.name = name
        self.x = x_offset + xLo
        self.y = y_offset + yLo
        self.width = xHi - xLo
        self.height = yHi - yLo
        self.refName = refName

class Net(object):
    def __init__(self,name, degree, pins_name,parasitic_cap):
        self.name = name
        self.degree = degree
        self.pins_name = pins_name
        self.xLo = 999999
        self.yLo = 999999
        self.xHi = -1
        self.yHi = -1
        self.parasitic_cap = parasitic_cap
    
    def set_net_boundary(self, xLo, yLo, xHi, yHi):
        self.xLo = xLo
        self.yLo = yLo
        self.xHi = xHi
        self.yHi = yHi

def read_dataset(raw_dataset_path):
    layout_objs = []
    for rundir in os.listdir(raw_dataset_path):
      
        print(rundir)
        no = int(rundir.split("_")[1])
        with open("{}/{}/data_layout.json".format(raw_dataset_path,rundir)) as f:
            layout_json_data = json.load(f)
        with open("{}/{}/data_net.json".format(raw_dataset_path,rundir)) as f:
            net_json_data = json.load(f)

        layout_obj = Layout()
        layout_obj.no = no
        for d_name in layout_json_data:
            device_info = layout_json_data[d_name]
                
            device_obj = Device(device_info["name"],device_info["x_offset"],device_info["y_offset"],device_info["xLo"],device_info["yLo"],device_info["xHi"],device_info["yHi"],device_info["refName"])
            layout_obj.add_device(device_obj)
        for n_name in net_json_data:
            net_info = net_json_data[n_name]
            net_obj = Net(net_info["name"],net_info["degree"],net_info["pins"],net_info["parasitic_cap"])
            layout_obj.add_net(net_obj)
        print(layout_obj.xLo, layout_obj.yLo,layout_obj.xHi,layout_obj.yHi)
        layout_objs.append(layout_obj)
    return layout_objs

def generate_device_type_map():
    device_to_type_map = {}
    for d in nmos_set:
        device_to_type_map[d] = "nmos"
    for d in pmos_set:
        device_to_type_map[d] = "pmos"
    for d in capacitor_set:
        device_to_type_map[d] = "cap"
    for d in resistor_set:
        device_to_type_map[d] = "res"
    
    return device_to_type_map

def calculate_device_map(layout_obj,device_to_type_map, bin_size=100):
    num_bins_x = floor(layout_obj.xHi/bin_size)
    num_bins_y = floor(layout_obj.yHi/bin_size)
    pin_map = {
        "nmos":np.zeros((num_bins_y,num_bins_x)),
        "pmos":np.zeros((num_bins_y,num_bins_x)),
        "cap":np.zeros((num_bins_y,num_bins_x)),
        "res":np.zeros((num_bins_y,num_bins_x))
    }
    for device_name in layout_obj.devices:
        device_obj = layout_obj.devices[device_name]
        device_type = device_obj.refName
        bin_x_lo, bin_y_lo = loc2bin(device_obj.x, device_obj.y, bin_size, bin_size, num_bins_x, num_bins_y)
        bin_x_hi, bin_y_hi = loc2bin(device_obj.x + device_obj.width, device_obj.y+device_obj.height, bin_size, bin_size, num_bins_x, num_bins_y)
        pin_map[device_to_type_map[device_type]][int(bin_y_lo):int(bin_y_hi)+1,int(bin_x_lo):int(bin_x_hi)+1]=1
                  
    return pin_map

if __name__=='__main__':
    raw_dataset_path = "/Users/leslie/Desktop/research/code/analog/PostsimNet/workspace/dataset/ota1/"
    design_name = "ota1"
    device_to_type_map = generate_device_type_map()
    layout_objects = read_dataset(raw_dataset_path)
    if not os.path.exists("dataset/{}".format(design_name)):
        subprocess.call("mkdir dataset/{}".format(design_name),shell=True)
    for layout_obj in layout_objects:
        no = layout_obj.no
        pin_map = calculate_device_map(layout_obj, device_to_type_map)
        if not os.path.exists("dataset/{}/{}_{}".format(design_name,design_name,no)):
            subprocess.call("mkdir dataset/{}/{}_{}".format(design_name,design_name,no),shell=True)
        for device_type in pin_map:
            filename = "dataset/{}/{}_{}/{}.png".format(design_name,design_name,no,device_type)
            img = pin_map[device_type]
            plt.imsave(filename, img, cmap = cm.gray, vmin=0, vmax=4)


