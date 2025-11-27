import os
import pickle
from glob import glob
import re
from sys import path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from natsort.natsort import natsorted
from torch.autograd import Variable
from torch.functional import Tensor


def is_numpy_file(filename):
    return any(filename.endswith(extension) for extension in [".npy",".npz"])

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in [".jpg"])

def is_png_file(filename):
    return any(filename.endswith(extension) for extension in [".png"])

def is_pkl_file(filename):
    return any(filename.endswith(extension) for extension in [".pkl"])

def load_pkl(filename_):
    with open(filename_, 'rb') as f:
        ret_dict = pickle.load(f)
    return ret_dict    

def save_dict(dict_, filename_):
    with open(filename_, 'wb') as f:
        pickle.dump(dict_, f)    

def load_npy(filepath):
    img = np.load(filepath)
    return img

def load_img(filepath):
    img = cv2.cvtColor(cv2.imread(filepath), cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32)
    img = img/255.
    return img

def save_img(filepath, img):
    cv2.imwrite(filepath,cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def myPSNR(tar_img, prd_img):
    imdff = torch.clamp(prd_img,0,1) - torch.clamp(tar_img,0,1)
    rmse = (imdff**2).mean().sqrt()
    if rmse == 0:
        return torch.tensor(10)
    ps = 20*torch.log10(1/rmse)
    return ps

def myRMSE(tar_img, prd_img):
    imdff = prd_img - tar_img
    rmse = (imdff**2).mean().sqrt()
    return rmse 



def denormalize(image):
    norm_range_max = 3072
    norm_range_min = -1024
    image = image * (norm_range_max - norm_range_min) + norm_range_min
    return image

def trunc(mat):
    truncMax = 240
    truncMin = -160
    mat[mat <= truncMin] = truncMin
    mat[mat >= truncMax] = truncMax
    return mat

def truncPSNR(tar_img, prd_img):
    truncMax = 240
    truncMin = -160
    tar_img = trunc(denormalize(tar_img.squeeze()))
    prd_img = trunc(denormalize(prd_img.squeeze()))
    imdff = prd_img - tar_img
    mse = (imdff**2).mean()
    return 10*torch.log10(((truncMax-truncMin)**2)/mse)

def truncRMSE(tar_img, prd_img):
    tar_img = trunc(denormalize(tar_img.squeeze()))
    prd_img = trunc(denormalize(prd_img.squeeze()))
    imdff = prd_img - tar_img
    rmse = (imdff**2).mean().sqrt()
    return rmse 

def batch_PSNR(img1, img2, average=False):
    PSNR = []
    for im1, im2 in zip(img1, img2):
        psnr = truncPSNR(im1, im2)
        PSNR.append(psnr)
    return sum(PSNR)/len(PSNR) if average else sum(PSNR)

def stitch_PSNR(img1,img2,ps):
    PSNR = []
    patches = img1.shape[0]
    patches_per_image = 512**2 // ps**2
    image_count = patches//patches_per_image
    for i in range(image_count):
        inp = np.zeros(512,512)
        gt = np.zeros(512,512)
        for j in range(512//ps):
            for k in range(512//ps):
                inp[j*ps:j*ps+ps] = img1[i*patches_per_image+j+k,:,:] 
                gt[j*ps:j*ps+ps] = img2[i*patches_per_image+j+k,:,:]
        psnr = truncPSNR(inp,gt)
        PSNR.append(psnr)
    return sum(PSNR) 
def getFiles(patient_list,src):
    clean_files = []
    noisy_files = []
    for patient in patient_list:
        clean_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ff]ull [Dd]ose [Ii]mages-*/**"))))
        noisy_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ll]ow [Dd]ose [Ii]mages-*/**"))))

    print("Total Images: {}, Estimated Patches: {}".format(len(noisy_files),len(noisy_files)*16))
    return clean_files,noisy_files

def normalize(patch):
    MIN_B = -1024.0
    MAX_B = 3072.0
    patch = (patch - MIN_B)/(MAX_B-MIN_B)
    patch[patch<0] = 0
    patch[patch>1] = 1
    return patch

def get_pixels_hu(slice):
    image = slice.pixel_array
    # Convert to int16 (from sometimes int16), 
    # should be possible as values should always be low enough (<32k)
    image = image.astype(np.int16)

    # Set outside-of-scan pixels to 0
    # The intercept is usually -1024, so air is approximately 0
    image[image == -2000] = 0
    
    # Convert to Hounsfield units (HU)
        
    intercept = slice.RescaleIntercept
    slope = slice.RescaleSlope
    
    if slope != 1:
        image = slope * image.astype(np.float64)
        image = image.astype(np.int16)
        
    image += np.int16(intercept)
    
    return np.array(image, dtype=np.int16)

def split_arr(arr:Tensor,patch_size,stride=32):    ## 512*512 to 32*32
    # pad = (16, 16, 16, 16) # pad by (0, 1), (2, 1), and (3, 3)
    # arr = nn.functional.pad(arr, pad, "constant", 0)
    _,_,h,w = arr.shape
    num = h//stride
    arrs = torch.zeros(num*num,1,patch_size,patch_size)

    for i in range(num):
        for j in range(num):
            arrs[i*num+j,0] = arr[0,0,i*stride:i*stride+patch_size,j*stride:j*stride+patch_size]
    return arrs
    # result = arr.unfold(2,patch_size,stride).unfold(3,patch_size,patch_size)
    # unfold_shape = result.shape
    # result = arr.contiguous().view(-1,1,patch_size,patch_size)
    # return  unfold_shape,result

def agg_arr(arrs:Tensor,size, stride=32):  ## from 32*32 to size 512*512
    arr = torch.zeros(size, size)
    n,_,h,w = arrs.shape
    num = size//stride
    for i in range(num):
        for j in range(num):
            arr[i*stride:(i+1)*stride,j*stride:(j+1)*stride] = arrs[i*num+j,:,:,:]
    return arr.unsqueeze(0).unsqueeze(1)
    # result = arrs.view(unfold_shape)
    # result = result.permute(0,1,2,4,3,5)
    # result = result.contiguous().view(1,1,512,512)
    # return result

def fast_patch(arrs:Tensor,ps):
    n,_,h,w = arrs.shape
    patches = arrs.unfold(2,ps,ps).unfold(3,ps,ps)
    unfold_shape = patches.shape
    patches = patches.contiguous().view(-1,1,ps,ps)

    return patches,unfold_shape

def fast_stitch(arrs:Tensor,size,unfold_shape):
    images = arrs.view(unfold_shape)
    images = images.permute(0,1,2,4,3,5).contiguous()
    images = images.view(-1,1,size,size)
    return images

def compute_SSIM(img1, img2, data_range, window_size=11, channel=1, size_average=True):
    # referred from https://github.com/Po-Hsun-Su/pytorch-ssim
    if len(img1.size()) == 2:
        shape_ = img1.shape[-1]
        img1 = img1.view(1,1,shape_ ,shape_ )
        img2 = img2.view(1,1,shape_ ,shape_ )
    window = create_window(window_size, channel)
    window = window.type_as(img1)

    mu1 = F.conv2d(img1, window, padding=window_size//2)
    mu2 = F.conv2d(img2, window, padding=window_size//2)
    mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)
    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2) - mu1_mu2

    C1, C2 = (0.01*data_range)**2, (0.03*data_range)**2
    #C1, C2 = 0.01**2, 0.03**2

    ssim_map = ((2*mu1_mu2+C1)*(2*sigma12+C2)) / ((mu1_sq+mu2_sq+C1)*(sigma1_sq+sigma2_sq+C2))
    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                                            (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(img1, img2):
    '''calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1, img2))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')

def gaussian(window_size, sigma):
    gauss = torch.Tensor([np.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window
