from .backbone import *

def model_entry(config):
    return globals()[config['type']](**config['kwargs'])