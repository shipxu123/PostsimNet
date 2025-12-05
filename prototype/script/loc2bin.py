##
# @file   loc2bin.py
# @author Siting Liu
# @date   Apr 2022
# @brief  convert cell location to bin index for timing prediction project 
#

import numpy as np


def loc2bin(x, y, bin_size_x, bin_size_y, num_bins_x, num_bins_y):
    """
    @brief convert location (x, y) to the bin index (bin_x, bin_y)
    @param x location x 
    @param y location y
    @param bin_size_x bin size in the x coordinate
    @param bin_size_y bin size in the y coordinate
    @param num_bins_x the number of bin in the x coordinate
    @param num_bins_y the number of bin in the y coordinate
    @output bin_x bin index in the x coordinate
    @output bin_y bin index in the y coordinate
    """
    bin_x = np.clip(np.floor(x / bin_size_x), 0, num_bins_x)
    bin_y = np.clip(np.floor(y / bin_size_y), 0, num_bins_y)

    return bin_x, bin_y

if __name__=='__main__':
    x = np.arange(100)
    y = np.arange(100)

    bin_x, bin_y = loc2bin(x, y, 1.2, 1.4, 512, 512)

    print(bin_x)
    print(bin_y)