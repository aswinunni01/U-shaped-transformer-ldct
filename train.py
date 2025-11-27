import os
import sys
import csv
from typing import List

from torch.functional import Tensor

from dataset import ct_dataset, ct_dataset_new, get_loader

# add dir
dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name,'./auxiliary/'))
print(dir_name)

import argparse
import options

######### parser ###########
opt = options.Options().init(argparse.ArgumentParser(description='image denoising')).parse_args()
print(opt)

MIN_B = opt.min_b
MAX_B = opt.max_b
import utils
######### Set GPUs ###########
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu
import torch
torch.backends.cudnn.benchmark = True

# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# print(device)
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import random
import time
import numpy as np
import datetime
import piq
from losses import CharbonnierLoss, SSIMLoss, CompoundLoss, EdgeLoss, VGGLoss, WaveletLoss, KLDivLoss, MultiMetricLoss, L_spa, L_exp, L_TV
from warmup_scheduler import GradualWarmupScheduler
from torch.optim.lr_scheduler import StepLR
from timm.utils import NativeScaler
from utils.loader import  get_training_data, get_training_data_auto_patch,get_validation_data, get_validation_data_auto_patch, get_validation_data_dicom, get_training_data_dicom


######### Logs dir ###########
log_dir = os.path.join(opt.save_dir,'log', opt.arch+opt.env)
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
logname = os.path.join(log_dir,opt.arch +'-'+ opt.env + '.txt') 
print("Now time is : ",datetime.datetime.now().isoformat())
result_dir = os.path.join(log_dir, 'results')
model_dir  = os.path.join(log_dir, 'models')
utils.mkdir(result_dir)
utils.mkdir(model_dir)

# ######### Set Seeds ###########
random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)
torch.cuda.manual_seed_all(1234)

######### Model ###########
model_restoration = utils.get_arch(opt)

with open(logname,'a') as f:
    f.write(str(opt)+'\n')
    f.write(str(model_restoration)+'\n')

######### Optimizer ###########
start_epoch = 1
if opt.optimizer.lower() == 'adam':
    optimizer = optim.Adam(model_restoration.parameters(), lr=opt.lr_initial, betas=(0.9, 0.999),eps=1e-8, weight_decay=opt.weight_decay)
elif opt.optimizer.lower() == 'adamw':
        optimizer = optim.AdamW(model_restoration.parameters(), lr=opt.lr_initial, betas=(0.9, 0.999),eps=1e-8, weight_decay=opt.weight_decay)
else:
    raise Exception("Error optimizer...")


######### DataParallel ###########
model_restoration = torch.nn.DataParallel (model_restoration)
model_restoration.cuda()

######### Resume ###########
if opt.resume:
    path_chk_rest = opt.pretrain_weights
    utils.load_checkpoint(model_restoration,path_chk_rest)
    start_epoch = utils.load_start_epoch(path_chk_rest) + 1
    lr = utils.load_optim(optimizer, path_chk_rest)

    for p in optimizer.param_groups: p['lr'] = lr
    warmup = False
    new_lr = lr
    print('------------------------------------------------------------------------------')
    print("==> Resuming Training with learning rate:",new_lr)
    print('------------------------------------------------------------------------------')
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.nepoch-start_epoch+1, eta_min=1e-6)

######### Scheduler ###########
if opt.warmup:
    print("Using warmup and cosine strategy!")
    warmup_epochs = opt.warmup_epochs
    scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.nepoch-warmup_epochs, eta_min=1e-6)
    scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=warmup_epochs, after_scheduler=scheduler_cosine)
    optimizer.step()
    scheduler.step()
else:
    step = 50
    print("Using StepLR,step={}!".format(step))
    scheduler = StepLR(optimizer, step_size=step, gamma=0.5,last_epoch=start_epoch)
    optimizer.step()
    scheduler.step()


######### Loss ###########
# criterion = getLossFunction(opt.loss)
# print ("==> Using loss criteria - ", opt.loss)

if opt.loss == 'ssim':
    criterion = SSIMLoss(ssim_weight=opt.multiplier).cuda()
    print('==> Using loss criteria - SSIM Loss')
    print('==> With Multiplier - {}'.format(opt.multiplier))

elif opt.loss == 'wavelet':
    criterion = WaveletLoss().cuda()
    print('==> Using loss criteria - Wavelet Loss')

elif opt.loss == 'KLDiv':
    criterion = KLDivLoss().cuda()
    print('==> Using loss criteria - KLDiv Loss')

elif opt.loss == 'MultiLoss':
    criterion = None
    print('==> Using loss criteria - MultiMetric Loss')

elif opt.loss == 'EdgeLoss':
    criterion = EdgeLoss().cuda()
    print('==> Using loss criteria - Edge Loss')

elif opt.loss == 'zero-dce':
    criterion = None
    print('==> Using loss criteria - Zero-Dice Loss')

elif opt.loss == 'ms_ssim_char':
    criterion = None
    print('==> Using loss criteria - MS_SSIM_Char Loss')

elif opt.loss=='vgg':
    criterion=None
    print('==> Using loss criteria - VGG Loss')

elif opt.loss=='compound':
    criterion = CompoundLoss().cuda()
    print('==> Using loss criteria - Compound Loss')

elif opt.loss=='charbonnier':
    criterion = CharbonnierLoss().cuda()
    print('==> Using loss criteria - Charbonnier Loss')
# criterion = TVLoss().cuda()


######### DataLoader ###########
print('===> Loading datasets')
img_options_train = {'patch_size':opt.train_ps}
if(opt.dicom):
    # train_dataset = get_training_data_dicom(opt.train_dir,None)
    train_dataset = ct_dataset('train', 0, opt.train_dir, 'L506', opt.num_patches, opt.train_ps, None)
    train_loader = DataLoader(dataset=train_dataset, batch_size=opt.batch_size,shuffle=True,
                    num_workers=opt.train_workers,pin_memory=True, drop_last=False)

    # val_dataset = get_validation_data_dicom(opt.val_dir,None)
    val_dataset = ct_dataset('test', 0, opt.train_dir, 'L506', None, None, None)
    val_loader = DataLoader(dataset=val_dataset, batch_size=1,shuffle=False,
                    num_workers=opt.eval_workers,pin_memory=False, drop_last=False)
elif(opt.dicom_new):
    train_dataset = ct_dataset_new(opt.train_dir,img_options_train,True)
    train_loader = DataLoader(dataset=train_dataset, batch_size=opt.batch_size,shuffle=True,
                    num_workers=opt.train_workers,pin_memory=True, drop_last=False)
    val_dataset = ct_dataset_new(opt.val_dir)
    val_loader = DataLoader(dataset=val_dataset, batch_size=1,shuffle=False,
                    num_workers=opt.eval_workers,pin_memory=False, drop_last=False)
else:
    train_dataset = get_training_data(opt.train_dir, img_options_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=opt.batch_size, shuffle=True, 
            num_workers=opt.train_workers, pin_memory=True, drop_last=False)

    val_dataset = get_validation_data(opt.val_dir)
    val_loader = DataLoader(dataset=val_dataset, batch_size=opt.batch_size, shuffle=False, 
            num_workers=opt.eval_workers, pin_memory=False, drop_last=False)

len_trainset = train_dataset.__len__()
len_valset = val_dataset.__len__()
print("Sizeof training set: ", len_trainset,", sizeof validation set: ", len_valset)


######### validation ###########
with torch.no_grad():
    psnr_val = []
    ssim_val = []
    ms_ssim_val = []
    fsim_val = []
    rmse_val = []
    # brisque_val = 0
    for ii, data_val in enumerate((val_loader), 0):
        # Makes 3d matrix to 4d matrix [16 x 128 x 128] -> [16 x 1 x 128 x 128]
        target = data_val[0].cuda()
        input_ = data_val[1].cuda()
        if opt.arch == 'Uformer16Ch1':
            target:Tensor = target.unsqueeze(1).float()
            input_:Tensor = input_.unsqueeze(1).float()
        psnr_val.append(utils.truncPSNR(input_,target).item())  
        rmse_val.append(utils.truncRMSE(input_,target).item())
        
        input_ = utils.trunc(utils.denormalize(input_)).unsqueeze(1)
        target = utils.trunc(utils.denormalize(target)).unsqueeze(1)
        
        ssim_val.append(utils.compute_SSIM(input_,target,MAX_B-MIN_B).item())
        # psnr_val.append(utils.stitch_PSNR(input_, target).item())
        # torch.clamp(input_,0,1)
        # torch.clamp(target,0,1)
        # psnr_val.append(piq.psnr(input_,target,data_range=1.0))
        # psnr_val.append(piq.psnr(torch.clamp(input_,0,1),torch.clamp(target,0,1),data_range=1.0))
        # ssim_val.append(piq.ssim(torch.clamp(input_,0,1),torch.clamp(target,0,1),data_range=1.0,reduction='sum'))
        # fsim_val.append(piq.fsim(torch.clamp(input_,0,1),torch.clamp(target,0,1),data_range=1.0,reduction='sum',chromatic=False))
        # brisque_val.append(piq.brisque(input_,data_range=1.0))
    # psnr_val = (sum(psnr_val)/len(psnr_val)).tolist()
    psnr_val = (sum(psnr_val)/(len_valset))
    rmse_val = (sum(rmse_val)/len_valset)
    ssim_val = (sum(ssim_val)/len_valset)
    # fsim_val = (sum(fsim_val)/len_valset).tolist()
    # brisque_val = (sum(brisque_val)/len(brisque_val)).tolist()
    # print("PSNR:{}, SSIM:{}, FSIM:{}".format(round(psnr_val,5),round(ssim_val,5),round(fsim_val,5)))
    print('Input & GT (PSNR) -->%.4f dB,RMSE: %.4f,SSIM: %.4f'%(psnr_val,rmse_val,ssim_val))


######### train ###########
print('===> Start Epoch {} End Epoch {}'.format(start_epoch,opt.nepoch))
best_psnr = 0
best_ssim = 0
best_fsim = 0
best_brisque = 0
best_epoch = 0
best_iter = 0
eval_now = len(train_loader)//opt.num_eval
print("\nEvaluation after every {} Iterations !!!\n".format(eval_now))

loss_scaler = NativeScaler()
torch.cuda.empty_cache()
filename="data.csv"
for epoch in range(start_epoch, opt.nepoch + 1):
    epoch_start_time = time.time()
    epoch_loss = 0
    train_id = 1

    for i, data in enumerate(train_loader, 0): 
        # zero_grad
        optimizer.zero_grad()

        input_ = data[1].cuda()
        if opt.residual:
            target = (((data[1] - data[0])+1)/2).cuda()
        else:
            target = data[0].cuda()

        # Makes 3d matrix to 4d matrix [16 x 128 x 128] -> [16 x 1 x 128 x 128]
        if opt.env == 'Ch1':
            target = target.view(-1,1,opt.train_ps,opt.train_ps).float()
            input_ = input_.view(-1,1,opt.train_ps,opt.train_ps).float()
        if epoch>5:
            target, input_ = utils.MixUp_AUG().aug(target, input_)
        with torch.cuda.amp.autocast():
            restored = model_restoration(input_)
            if(opt.residual):
                restored = torch.clamp(restored,0,1)*2 - 1
            else:
                restored = torch.clamp(restored,0,1)
            loss = 0
            
            if(opt.residual):
                restored = input_-restored
            #### Setting loss criteria ####
            if(opt.loss == "zero-dce"):
                lspa_loss = L_spa().cuda()
                lexp_loss = L_exp(16,torch.mean(target).item()).cuda()
                char_loss = CharbonnierLoss().cuda()
                loss = torch.mean(lspa_loss(restored,input_))
                loss += 10*torch.mean(lexp_loss(restored))
                loss += char_loss(restored,target)
            elif(opt.loss=="ms_ssim_char"):
                char_loss = CharbonnierLoss().cuda()
                ms_ssim_loss = piq.MultiScaleSSIMLoss().cuda()
                loss = char_loss(restored,target)
                loss += ms_ssim_loss(restored,target)
            elif(opt.loss=="vgg"):
                multi_loss = MultiMetricLoss().cuda()
                vgg_loss = VGGLoss().cuda()
                loss = multi_loss(restored,target)
                loss += vgg_loss(restored,target)
            elif(opt.loss=="MultiLoss"):
                multi_loss = CharbonnierLoss().cuda()
                edge_loss = EdgeLoss().cuda()
                loss = multi_loss(restored,target)
                loss += edge_loss(restored,target)
            else:   
                loss = criterion(restored, target)
        loss_scaler(
                loss, optimizer,parameters=model_restoration.parameters())
        epoch_loss +=loss.item()

        #### Evaluation ####
        if (i+1)%eval_now==0 and i>0:
            with torch.no_grad():
                model_restoration.eval()
                psnr_val = []
                ssim_val = []
                ms_ssim_val = []
                fsim_val = []
                brisque_val = 0
                for ii, data_val in enumerate((val_loader), 0):
                    if opt.residual:
                        input_ = data_val[1].cuda()
                        target = (((data_val[1]-data_val[0])+1)/2).cuda()
                    else:
                        target = data_val[0].cuda()
                        input_ = data_val[1].cuda()

                    # Makes 3d matrix to 4d matrix [16 x 128 x 128] -> [16 x 1 x 128 x 128]
                    if opt.env == 'Ch1':
                        target = target.unsqueeze(1).float()
                        input_ = input_.unsqueeze(1).float()
                        # input_ = utils.split_arr(input_,opt.train_ps,opt.train_ps).cuda()
                        input_,unfold_shape = utils.fast_patch(input_,opt.train_ps)

                    with torch.cuda.amp.autocast():
                        restored = model_restoration(input_)
                    restored = utils.fast_stitch(restored,512,unfold_shape)
                    input_ = utils.fast_stitch(restored,512,unfold_shape)
                    # restored = utils.agg_arr(restored,unfold_shape,opt.train_ps,opt.train_ps)
                    
                    restored = torch.clamp(restored,0,1)
                    if opt.residual:
                        restored = restored*2-1
                        restored = torch.clamp((input_-restored).float(),0,1)

                    psnr_val.append(utils.truncPSNR(restored, target).item())

                    # Denormalize & Zero Shift
                    restored = utils.trunc(utils.denormalize(restored)) - MIN_B
                    target = utils.trunc(utils.denormalize(target)) - MIN_B

                    ssim_val.append(utils.compute_SSIM(restored,target,MAX_B-MIN_B).item())
                    fsim_val.append(piq.fsim(restored,target,data_range=MAX_B-MIN_B, reduction='sum',chromatic=False).item())
                    
                    # brisque_val.append(piq.brisque(restored,data_range=1.0))

                # psnr_val_rgb = sum(psnr_val_rgb)/len_valset
                # psnr_val = (sum(psnr_val)/len(psnr_val)).tolist()
                psnr_val = (sum(psnr_val)/len(psnr_val))
                ssim_val = (sum(ssim_val)/len_valset)
                fsim_val = (sum(fsim_val)/len_valset)
                # brisque_val = (sum(brisque_val)/len(brisque_val)).tolist()

                #['Epoch','Iterations','PSNR','SSIM','FSIM','BRISQUE']
                data=np.array([epoch,i,psnr_val,ssim_val,fsim_val,epoch_loss])
                # np.savetxt(filename, data, delimiter=',')
                with open(filename, 'a') as csvfile: 
                    # creating a csv writer object 
                    csvwriter = csv.writer(csvfile) 
                    # writing the data 
                    csvwriter.writerow(data)
                    csvfile.close()

                # best of 5 model is taken
                if(psnr_val>=best_psnr or ssim_val >= best_ssim):
                    best_ssim = ssim_val
                    best_fsim = fsim_val
                    best_brisque = brisque_val
                    best_psnr = psnr_val
                    best_epoch = epoch
                    best_iter = i 
                    torch.save({'epoch': epoch, 
                                'state_dict': model_restoration.state_dict(),
                                'optimizer' : optimizer.state_dict()
                                }, os.path.join(model_dir,"model_best.pth"))

                print("[Ep %d it %d\t PSNR: %.4f SSIM: %.4f FSIM: %.4f BRISQUE: %.4f\t] ----  [best_Ep_LDCT %d best_it_LDCT %d Best_PSNR_LDCT %.4f Best_SSIM_LDCT %.4f Best_FSIM_LDCT %.4f Best_BRISQUE_LDCT %.4f] " % (epoch, i, psnr_val,ssim_val,fsim_val,brisque_val,best_epoch,best_iter,best_psnr,best_ssim,best_fsim,best_brisque))
                with open(logname,'a') as f:
                    f.write("[Ep %d it %d\t PSNR: %.4f SSIM: %.4f FSIM: %.4f BRISQUE: %.4f\t] ----  [best_Ep_LDCT %d best_it_LDCT %d Best_PSNR_LDCT %.4f Best_SSIM_LDCT %.4f Best_FSIM_LDCT %.4f Best_BRISQUE_LDCT %.4f] " % (epoch, i, psnr_val,ssim_val,fsim_val,brisque_val,best_epoch,best_iter,best_psnr,best_ssim,best_fsim,best_brisque)+'\n')
                model_restoration.train()
                torch.cuda.empty_cache()
    optimizer.step()
    scheduler.step()
    
    print("------------------------------------------------------------------")
    print("Epoch: {}\tTime: {:.4f}\tLoss: {:.4f}\tLearningRate {:.6f}".format(epoch, time.time()-epoch_start_time,epoch_loss, scheduler.get_last_lr()[0]))
    print("------------------------------------------------------------------")
    with open(logname,'a') as f:
        f.write("Epoch: {}\tTime: {:.4f}\tLoss: {:.4f}\tLearningRate {:.6f}".format(epoch, time.time()-epoch_start_time,epoch_loss, scheduler.get_last_lr()[0])+'\n')

    torch.save({'epoch': epoch, 
                'state_dict': model_restoration.state_dict(),
                'optimizer' : optimizer.state_dict()
                }, os.path.join(model_dir,"model_latest.pth"))   

    if epoch%opt.checkpoint == 0:
        torch.save({'epoch': epoch, 
                    'state_dict': model_restoration.state_dict(),
                    'optimizer' : optimizer.state_dict()
                    }, os.path.join(model_dir,"model_epoch_{}.pth".format(epoch))) 
print("Now time is : ",datetime.datetime.now().isoformat())
