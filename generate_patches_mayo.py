from glob import glob
from tqdm import tqdm
import numpy as np
import os
from natsort import natsorted
from joblib import Parallel, delayed
import argparse
import pydicom

import utils

parser = argparse.ArgumentParser(description='Generate patches from Full Resolution images')
parser.add_argument('--src_dir', default='../input/mayo-dataset/L506/L506/', type=str, help='Directory for full resolution images')
parser.add_argument('--patch_dir', default='./dataset/',type=str, help='Directory for image patches')
parser.add_argument('--ps', default=128, type=int, help='Image Patch Size')
parser.add_argument('--num_patches', default=4, type=int, help='Number of patches per image')
parser.add_argument('--num_cores', default=10, type=int, help='Number of CPU Cores')
parser.add_argument('--val', action='store_true', default=False, help='Patch generation for validation')
parser.add_argument('--holdout', action='store_true', default=False, help='Patch generation for validation')
parser.add_argument('--single',action='store_true',default=False, help='Validation on single patient')
parser.add_argument('--patient',default="L506",type=str,help="generate single patient patches")
parser.add_argument('--normalize', action='store_true',default=False, help='Normalize values to range of 0-1')
parser.add_argument('--use_hu', action='store_true',default=False, help='Normalize values to range of 0-1 with min')
parser.add_argument('--random', action='store_true',default=False, help='Randomize patch generation')
parser.add_argument('--file_limit',default=0,type=int, help="Limit number of files read")
parser.add_argument('--no_patch',action='store_true',default=False, help="Save full image as is")
parser.add_argument('--old_dataset',action='store_true',default=False, help="Test using lowdosect dataset")
parser.add_argument('--residual', action='store_true', default=False, help='residual training')
parser.add_argument('--c',default=-1,type=int,help="Number of C folders")
parser.add_argument('--l',default=-1,type=int,help="Number of L folders")
parser.add_argument('--n',default=-1,type=int,help="Number of N folders")

args = parser.parse_args()

src = args.src_dir
patch_dir = args.patch_dir
PS = args.ps
ROI = 16
NUM_PATCHES = args.num_patches
NUM_CORES = args.num_cores

def save_files(i):

    noisy_file, clean_file = noisy_files[i], clean_files[i]
    noisy_file = pydicom.read_file(noisy_file)
    clean_file = pydicom.read_file(clean_file)
    if(args.use_hu):
        noisy_img = get_pixels_hu(noisy_file)
        clean_img = get_pixels_hu(clean_file)
    else:
        noisy_img = noisy_file.pixel_array
        clean_img = clean_file.pixel_array

#   residual training
    # if(args.residual):
    #     clean_img = np.abs(noisy_img-clean_img)

    if(args.normalize):
        MIN_B = -1024.0
        MAX_B = 3072.0
        noisy_img = np.clip((noisy_img - MIN_B)/(MAX_B-MIN_B),0,1)
        clean_img = np.clip((clean_img - MIN_B)/(MAX_B-MIN_B),0,1)
    H = noisy_img.shape[0]
    W = noisy_img.shape[1]
    if args.random:
        for j in range(NUM_PATCHES):
            rr = np.random.randint(0, H - PS)
            cc = np.random.randint(0, W - PS)
            noisy_patch = noisy_img[rr:rr + PS, cc:cc + PS]
            clean_patch = clean_img[rr:rr + PS, cc:cc + PS]
            residual_patch = noisy_patch-clean_patch
            np.savez(os.path.join(patch_dir,'{}_{}'.format(i+1,j+1)),input=noisy_patch,groundtruth=clean_patch,residual=residual_patch)
    
    elif args.no_patch:
        residual_patch = noisy_img-clean_img
        np.savez(os.path.join(patch_dir,'{}'.format(i+1)),input=noisy_img,groundtruth=clean_img,residual=residual_patch)

    else:
        j=0
        k=0
        while j*PS+PS  <= H:
            while k*PS+PS <= W:
                noisy_patch = noisy_img[j*PS:j*PS+PS,k*PS:k*PS+PS]
                clean_patch = clean_img[j*PS:j*PS+PS,k*PS:k*PS+PS]
                np.savez(os.path.join(patch_dir,'{}_{}_{}'.format(i+1,j+1,k+1)),input=noisy_patch,groundtruth=clean_patch)
                k+=1
            k=0
            j+=1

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

def getFiles(patient_list):
    clean_files = []
    noisy_files = []
    for patient in patients:
        clean_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ff]ull [Dd]ose [Ii]mages-*/**"))))
        noisy_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ll]ow [Dd]ose [Ii]mages-*/**"))))

    print("Total Images: {}, Estimated Patches: {}".format(len(noisy_files),len(noisy_files)*NUM_PATCHES))
    return (clean_files,noisy_files)

if(args.old_dataset and args.val):
    patients = ['C280','L014','N100']
    clean_files = []
    noisy_files = []
    for patient in patients:
        clean_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ff]ull [Dd]ose [Ii]mages-*/**"))))
        noisy_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ll]ow [Dd]ose [Ii]mages-*/**"))))

    val_glob_full = set(clean_files)
    val_glob_quarter = set(noisy_files)

    utils.mkdir(patch_dir)

    Parallel(n_jobs=NUM_CORES)(delayed(save_files)(i) for i in tqdm(range(len(noisy_files))))

elif(args.old_dataset):
    C = []
    L = []
    N = []
    exclude_list = ['L014','L145','L187','L123','L186','L056','L219','L075','L241','L209','L266','L277','L058','N100']
    for (_, dirnames, _) in os.walk(src):
        for dirname in dirnames:
            if(dirname[0]=='C'):
                C.append(dirname)
            elif(dirname[0]=='L' and (dirname[0] not in exclude_list)):
                L.append(dirname)
            else:
                N.append(dirname)
        break
    print("C:{}, L:{}, N:{}".format(len(C),len(L),len(N)))
    if(args.c!=-1):
        C_train = C[:args.c]
        C_val = C[args.c:-1]
    if(args.l!=-1):
        L_train = L[:args.l]
        L_val = L[args.l:-1]
        L.extend(exclude_list)
    if(args.n!=-1):
        N_train = N[:args.n]
        N_val = L[args.l:-1]
    
    patients = C_train
    patients.extend(L_train)
    patients.extend(N_train)

    clean_files,noisy_files = getFiles(patients)
    train_data_size = len(noisy_files)
    
    utils.mkdir(os.path.join(patch_dir,'train'))
    root_dir = patch_dir
    patch_dir = os.path.join(patch_dir,'train')
    Parallel(n_jobs=NUM_CORES)(delayed(save_files)(i) for i in tqdm(range(len(noisy_files))))
    
    # patients = C_val
    # patients.extend(L_val)
    # patients.extend(N_val)

    # clean_files,noisy_files = getFiles(patients)
    # val_data_size = len(noisy_files)

    # args.no_patch = True
    # patch_dir = os.path.join(root_dir,'val')

    # utils.mkdir(os.path.join(patch_dir,'val'))
    # Parallel(n_jobs=NUM_CORES)(delayed(save_files)(i) for i in tqdm(range(len(noisy_files))))
    
    print('Train Data Size: {}, Validation Data Size: {}'.format(train_data_size,0))
else:
    val_glob_full = set(glob(os.path.join(src,"3mm B30/full*/**/L333/**/**")))
    holdout_glob_full = set(glob(os.path.join(src,"3mm B30/full*/**/L506/**/**")))
    train_glob_full = set(glob(os.path.join(src,"3mm B30/full*/**/**/**/**"))) - val_glob_full - holdout_glob_full

    val_glob_quarter = set(glob(os.path.join(src,"3mm B30/quarter*/**/L333/**/**")))
    holdout_glob_quarter = set(glob(os.path.join(src,"3mm B30/quarter*/**/L506/**/**")))
    train_glob_quarter = set(glob(os.path.join(src,"3mm B30/quarter*/**/**/**/**"))) - val_glob_quarter - holdout_glob_quarter





if not args.old_dataset:
    if args.val:
        clean_files = natsorted(val_glob_full)
        noisy_files = natsorted(val_glob_quarter)
        print("==> Generating patches in validation mode for patient L333")
    elif args.holdout:
        clean_files = natsorted(holdout_glob_full)
        noisy_files = natsorted(holdout_glob_quarter)
        print("==> Generating patches in validation mode for patient L506")
    else:
        clean_files = natsorted(train_glob_full)
        noisy_files = natsorted(train_glob_quarter)
        print("==> Generating patches in training mode for all patients (Except L506,L333)")
    if args.file_limit:
        clean_files = clean_files[:args.file_limit]
        noisy_files = noisy_files[:args.file_limit]

    if os.path.exists(patch_dir):
        os.system("rm -r {}".format(patch_dir))
    os.makedirs(patch_dir)
    Parallel(n_jobs=NUM_CORES)(delayed(save_files)(i) for i in tqdm(range(len(noisy_files))))
    print("==> Patch Generation completed")
    print("Saved to ", patch_dir)
