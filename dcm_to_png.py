from glob import glob
from tqdm import tqdm
import numpy as np
import os
from natsort import natsorted
import cv2
from joblib import Parallel, delayed
import multiprocessing
import argparse
import pydicom
from skimage import exposure

parser = argparse.ArgumentParser(description='Generate patches from Full Resolution images')
parser.add_argument('--src_dir', default='../input/lowdosect/manifest-1623308542701/LDCT-and-Projection-data/', type=str, help='Directory for full resolution images')
parser.add_argument('--tar_dir', default='./dataset/train/',type=str, help='Directory for image patches')
parser.add_argument('--num_cores', default=10, type=int, help='Number of CPU Cores')
parser.add_argument('--val', action='store_true', default=False, help='Patch generation for validation')
parser.add_argument('--patient',default="C202",type=str,help="generate single patient patches")
parser.add_argument('--contrast', action='store_true', default=False, help='Add Contrast to images(patches)')


args = parser.parse_args()

src = args.src_dir
tar = args.tar_dir
NUM_CORES = args.num_cores

if args.val:
    clean_files = natsorted(glob(os.path.join(src,args.patient,"*/*-[Ff]ull [Dd]ose [Ii]mages-*/**")))
    noisy_files = natsorted(glob(os.path.join(src,args.patient,"*/*-[Ll]ow [Dd]ose [Ii]mages-*/**")))
else:
    clean_files = natsorted(glob(os.path.join(src,"[CLN][0][0-6][0-9]/*/*-[Ff]ull [Dd]ose [Ii]mages-*/**")))
    noisy_files = natsorted(glob(os.path.join(src,"[CLN][0][0-6][0-9]/*/*-[Ll]ow [Dd]ose [Ii]mages-*/**")))

noisy_patchDir = os.path.join(tar, 'input')
clean_patchDir = os.path.join(tar, 'groundtruth')

if os.path.exists(tar):
    os.system("rm -r {}".format(tar))

os.makedirs(noisy_patchDir)
os.makedirs(clean_patchDir)

def save_files(i):
    noisy_file, clean_file = noisy_files[i], clean_files[i]
    noisy_img = pydicom.read_file(noisy_file).pixel_array
    clean_img = pydicom.read_file(clean_file).pixel_array
    
    # add contrast if needed
    if args.contrast:
        noisy_img=(np.maximum(noisy_img,0)/noisy_img.max())*255
        noisy_img = np.uint8(noisy_img)

        clean_img=(np.maximum(clean_img,0)/clean_img.max())*255
        clean_img = np.uint8(clean_img)

    cv2.imwrite(os.path.join(noisy_patchDir,'{}.png'.format(i+1)), noisy_img)
    cv2.imwrite(os.path.join(clean_patchDir,'{}.png'.format(i+1)), clean_img)

Parallel(n_jobs=NUM_CORES)(delayed(save_files)(i) for i in tqdm(range(len(noisy_files))))