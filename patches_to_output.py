from glob import glob
import utils
from tqdm import tqdm
import numpy as np
import os
from natsort import natsorted
import cv2
from joblib import Parallel, delayed
import multiprocessing
import argparse
import pydicom
from PIL import Image

parser = argparse.ArgumentParser(description='Generate Full Resolution Images from Patches')
parser.add_argument('--src_dir', default='/kaggle/working/output/result', type=str, help='Directory for full resolution images')
parser.add_argument('--tar_dir', default='/kaggle/working/output/full_resolution',type=str, help='Directory for image patches')
parser.add_argument('--ps', default=128, type=int, help='Image Patch Size')
parser.add_argument('--num_patches', default=10, type=int, help='Number of patches per image')
parser.add_argument('--num_cores', default=10, type=int, help='Number of CPU Cores')
parser.add_argument('--val', action='store_true', default=False, help='Patch generation for validation')
parser.add_argument('--no_random', action='store_true', default=False, help='Disable random patches')
parser.add_argument('--patient',default="C202",type=str,help="generate single patient patches")

args = parser.parse_args()

src = args.src_dir
tar = args.tar_dir
PS = args.ps
ROI = 16
NUM_PATCHES = args.num_patches
NUM_CORES = args.num_cores

files = natsorted(glob(os.path.join(src,"*png")))


if os.path.exists(tar):
    os.system("rm -r {}".format(tar))

os.makedirs(tar)

def save_files():
    for i in tqdm(range(len(files))):
        image = np.zeros((512,512,3))
        for j in range(4):
            for k in range(4):
                file = cv2.imread(os.path.join(src,'{}_{}_{}.png'.format(i+1,j+1,k+1)))
                for patch_i in range(len(file)):
                    row = np.array(file[patch_i])
                    for patch_j in range(len(row)):
                        # print(file[patch_i][patch_j])
                        data = file[patch_i][patch_j]
                        image[j*PS+patch_i][k*PS+patch_j] = data 
        cv2.imwrite(os.path.join(tar,'{}.png'.format(i+1)),image)
            

if __name__ == "__main__":
    save_files()