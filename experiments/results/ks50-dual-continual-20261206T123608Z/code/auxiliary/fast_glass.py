from ctypes import CDLL, POINTER, c_int, c_int64, c_uint8
from pathlib import Path

import numpy as np
from skimage.filters import gaussian

_kernel = CDLL(str(Path(__file__).with_name("glass_kernel.so"))).move_pixels
_kernel.argtypes = [POINTER(c_uint8), c_int, c_int, c_int, c_int, POINTER(c_int64)]
_kernel.restype = None


def glass_blur(img, severity):
    sigma, radius, passes = [(0.7,1,2),(0.9,2,1),(1.,2,3),(1.1,3,2),(1.5,4,2)][severity-1]
    x = np.uint8(gaussian(np.array(img,dtype=np.float32)/255.,sigma=sigma,channel_axis=-1)*255)
    x = np.ascontiguousarray(x)
    height,width,channels = x.shape
    if channels != 3 or min(height,width) <= 2*radius+1:
        raise ValueError("expected an RGB image larger than the glass blur window")
    # The original NumPy tuple assignment reads views. Its second assignment
    # sees the first write, so the resulting operation copies one pixel.
    windows = passes * (height-2*radius) * (width-2*radius)
    offsets = np.random.randint(-radius,radius,size=(windows,2),dtype=np.int64)
    _kernel(x.ctypes.data_as(POINTER(c_uint8)),height,width,radius,passes,
            offsets.ctypes.data_as(POINTER(c_int64)))
    return np.clip(gaussian(x/255.,sigma=sigma,channel_axis=-1),0,1)*255
