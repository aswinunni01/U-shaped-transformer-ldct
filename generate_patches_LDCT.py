from glob import glob
import utils
from tqdm import tqdm
import numpy as np
import os
from natsort import natsorted
from joblib import Parallel, delayed
import argparse
import pydicom

def getFiles(patient_list):
    clean_files = []
    noisy_files = []
    for patient in patients:
        clean_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ff]ull [Dd]ose [Ii]mages-*/**"))))
        noisy_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ll]ow [Dd]ose [Ii]mages-*/**"))))

    print("Total Images: {}, Estimated Patches: {}".format(len(noisy_files),len(noisy_files)*16))
    return (clean_files,noisy_files)

def save_files(i,patch_dir):
    noisy_file, clean_file = noisy_files[i], clean_files[i]
    noisy_file = pydicom.read_file(noisy_file)
    clean_file = pydicom.read_file(clean_file)

    if(args.use_hu):
        noisy_img = get_pixels_hu(noisy_file)
        clean_img = get_pixels_hu(clean_file)
    else:
        noisy_img = noisy_file.pixel_array
        clean_img = clean_file.pixel_array

    if(args.normalize):
        MIN_B = -1024.0
        MAX_B = 3072.0
        noisy_img = (noisy_img - MIN_B)/(MAX_B-MIN_B)
        clean_img = (clean_img - MIN_B)/(MAX_B-MIN_B)
        noisy_img[noisy_img<0] = 0
        clean_img[clean_img<0] = 0
        noisy_img[noisy_img>1] = 1
        clean_img[clean_img>1] = 1


    H = noisy_img.shape[0]
    W = noisy_img.shape[1]

    if H==W:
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


parser = argparse.ArgumentParser(description='Generate patches from Full Resolution images')
parser.add_argument('--src_dir', default='../input/lowdosect/manifest-1623308542701/LDCT-and-Projection-data/', type=str, help='Directory for full resolution images')
parser.add_argument('--patch_dir', default='./dataset/',type=str, help='Directory for image patches')
parser.add_argument('--ps', default=128, type=int, help='Image Patch Size')
parser.add_argument('--num_patches', default=10, type=int, help='Number of patches per image')
parser.add_argument('--num_cores', default=10, type=int, help='Number of CPU Cores')
parser.add_argument('--val', action='store_true', default=False, help='Patch generation for validation')
parser.add_argument('--single',action='store_true',default=False, help='Validation on single patient')
parser.add_argument('--patient',default="C202",type=str,help="generate single patient patches")
parser.add_argument('--normalize', action='store_true',default=False, help='Normalize values to range of 0-1')
parser.add_argument('--use_hu', action='store_true',default=False, help='Normalize values to range of 0-1 with min')
parser.add_argument('--file_limit',default=0,type=int, help="Limit number of files read")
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

if args.val and args.single:
    clean_files = natsorted(glob(os.path.join(src,args.patient,"*/*-[Ff]ull [Dd]ose [Ii]mages-*/**")))
    noisy_files = natsorted(glob(os.path.join(src,args.patient,"*/*-[Ll]ow [Dd]ose [Ii]mages-*/**")))
elif args.val:
    patients = ['L116','N156','C280']
    clean_files = []
    noisy_files = []
    for patient in patients:
        clean_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ff]ull [Dd]ose [Ii]mages-*/**"))))
        noisy_files.extend(natsorted(glob(os.path.join(src,patient,"*/*-[Ll]ow [Dd]ose [Ii]mages-*/**"))))
else:
    C = []
    L = []
    N = []
    exclude_list = ['L014','L145','L187','L123','L186','L056','L219','L075','L241','L209','L266','L277','L058']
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
        L_val = L[args.l:-1]
    
    patients = C_train
    patients.extend(L_train)
    patients.extend(N_train)

    clean_files,noisy_files = getFiles(patients)
    train_data_size = len(noisy_files)
    
    utils.mkdir(os.path.join(patch_dir,'train'))
    Parallel(n_jobs=NUM_CORES)(delayed(save_files)(i,os.path.join(patch_dir,'train')) for i in tqdm(range(len(noisy_files))))
    
    patients = C_val
    patients.extend(L_train)
    patients.extend(N_train)

    clean_files,noisy_files = getFiles(patients)
    val_data_size = len(noisy_files)

    utils.mkdir(os.path.join(patch_dir,'val'))
    Parallel(n_jobs=NUM_CORES)(delayed(save_files)(i,os.path.join(patch_dir,'val')) for i in tqdm(range(len(noisy_files))))
    
    print('Train Data Size: {}, Validation Data Size: {}'.format(train_data_size,val_data_size))
    
            
    

if args.file_limit>0:
    clean_files = clean_files[:args.file_limit]
    noisy_files = noisy_files[:args.file_limit]
if os.path.exists(patch_dir):
    os.system("rm -r {}".format(patch_dir))

os.makedirs(patch_dir)




