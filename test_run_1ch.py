from glob import glob
import torch

from torch.utils.data.dataloader import DataLoader
from utils.loader import get_validation_data_dicom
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

from skimage import img_as_float32, img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio as psnr_loss
from skimage.metrics import structural_similarity as ssim_loss
from skimage.metrics import mean_squared_error as mse_loss
from skimage import exposure

parser = argparse.ArgumentParser(description='Generate Run Stitch')
parser.add_argument('--src_dir', default='../input/lowdosect/manifest-1623308542701/LDCT-and-Projection-data/',type=str, help='Directory for full resolution images')
parser.add_argument('--patch_dir', default='/kaggle/temp/patches',type=str, help='Directory for image patches')
parser.add_argument('--result_dir', default='/kaggle/working/result',type=str, help='Directory for saving results')
parser.add_argument('--ps', default=128, type=int, help='Image Patch Size')
parser.add_argument('--num_cores', default=10, type=int,help='Number of CPU Cores')
parser.add_argument('--patient', default="C202", type=str,help="generate single patient patches")
parser.add_argument('--val', action='store_true',default=False, help="Run with validation")
parser.add_argument('--weights', default='./log/vit16_0701_1/models/model_best.pth',type=str, help='Path to weights')
parser.add_argument('--gpus', default='0', type=str, help='CUDA_VISIBLE_DEVICES')
parser.add_argument('--arch', default='Uformer', type=str, help='arch')
parser.add_argument('--batch_size', default=1, type=int, help='Batch size for dataloader')
parser.add_argument('--embed_dim', type=int, default=16, help='number of data loading workers')    
parser.add_argument('--win_size', type=int, default=8, help='number of data loading workers')
parser.add_argument('--token_embed', type=str,default='linear', help='linear/conv token embedding')
parser.add_argument('--token_mlp', type=str,default='leff', help='ffn/leff token mlp')
parser.add_argument('--contrast', action='store_true', default=False, help='Add Contrast to images(patches)')
parser.add_argument('--patches_generated',action='store_true', default=False, help='If patches are already generated')
parser.add_argument('--normalize',action='store_true', default=False, help='normalize input images')
parser.add_argument('--file_limit',type=int, default=-1, help='Limit number of files')

parser.add_argument('--train_ps', type=int, default=128, help='patch size of training sample')

args = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

PS = args.ps
NUM_CORES = args.num_cores

src_dir = args.src_dir
patch_dir = args.patch_dir
result_dir = args.result_dir
result_patch_dir = os.path.join(result_dir, 'patches')

os.makedirs(result_patch_dir)
if(not args.patches_generated):
    os.makedirs(patch_dir)

clean_files = natsorted(
    glob(os.path.join(src_dir, args.patient, "*/*-[Ff]ull [Dd]ose [Ii]mages-*/**")))
noisy_files = natsorted(glob(os.path.join(
    src_dir, args.patient, "*/*-[Ll]ow [Dd]ose [Ii]mages-*/**")))

if args.file_limit!=-1:
    clean_files = clean_files[:args.file_limit]
    noisy_files = noisy_files[:args.file_limit]

def generatePatches():
    for i in tqdm(range(len(noisy_files))):
        noisy_img = pydicom.read_file(noisy_files[i]).pixel_array
        clean_img = pydicom.read_file(clean_files[i]).pixel_array

        if(args.normalize):
            noisy_img = noisy_img/np.max(noisy_img)
            clean_img = clean_img/np.max(clean_img)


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

def runModel():
    files = []
    utils.mkdir(args.result_dir)

    test_dataset = get_validation_data_dicom(patch_dir,None)
    test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=8, drop_last=False)

    model_restoration= utils.get_arch(args)
    model_restoration = torch.nn.DataParallel(model_restoration)

    utils.load_checkpoint(model_restoration,args.weights)
    print("===>Testing using weights: ", args.weights)

    model_restoration.cuda()
    model_restoration.eval()

    with torch.no_grad():
        psnr_val_rgb = []
        ssim_val_rgb = []
        mse_val_rgb = []
        for ii, data_test in enumerate(tqdm(test_loader), 0):
            rgb_gt = data_test[0].numpy().float().squeeze().unsqueeze(0)
            rgb_noisy = data_test[1].cuda().float().squeeze().unsqueeze(0)
            filenames = data_test[2]
            print("Shape rbg_gt: {}".format(rgb_gt.shape()))
            print("Shape rbg_noisy: {}".format(rgb_gt.shape()))

            rgb_restored = model_restoration(rgb_noisy)
            rgb_restored = torch.clamp(rgb_restored,0,1).cpu().numpy()
            if(args.val):
                psnr_val_rgb.append(psnr_loss(rgb_restored, rgb_gt))
                ssim_val_rgb.append(ssim_loss(rgb_restored, rgb_gt))
                mse_val_rgb.append(mse_loss(rgb_restored,rgb_gt))
            
            save_file = os.path.join(result_patch_dir,filenames[0])
            files.append(save_file)
            utils.save_img(save_file, img_as_ubyte(rgb_restored))
    
    if(args.val):
        psnr_val_rgb = sum(psnr_val_rgb)/len(test_dataset)
        ssim_val_rgb = sum(ssim_val_rgb)/len(test_dataset)
        mse_val_rgb = sum(mse_val_rgb)/len(test_dataset)
        print("PSNR: %f, SSIM: %f ,MSE: %f" %(psnr_val_rgb,ssim_val_rgb,mse_val_rgb))
    return files

def stitchOutput(files):
    for i in tqdm(range(len(files)//16)):
        image = np.zeros((512,512,3))
        for j in range(4):
            for k in range(4):
                file = cv2.imread(os.path.join(result_patch_dir,'{}_{}_{}.png'.format(i+1,j+1,k+1)))
                # if(file != None):
                #     print("Error file not found: {}-{}-{}.png".format(i+1,j+1,k+1))
                #     continue
                for patch_i in range(len(file)):
                    row = np.array(file[patch_i])
                    for patch_j in range(len(row)):
                        # print(file[patch_i][patch_j])
                        data = file[patch_i][patch_j]
                        image[j*PS+patch_i][k*PS+patch_j] = data 
        cv2.imwrite(os.path.join(result_dir,'{}.png'.format(i+1)),image)

print("noisy: {},clean {}".format(len(noisy_files),len(clean_files)))
#Generate Patches
if(not args.patches_generated):
    generatePatches()
#Run model and generate output files
files = runModel()
print(len(files))
#stitch output files
stitchOutput(files)