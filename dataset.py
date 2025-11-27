from natsort.natsort import natsorted
import utils
from utils.image_utils import is_numpy_file
import numpy as np
import os
from torch.utils.data import Dataset
import torch
from utils import is_png_file, load_img, Augment_RGB_torch
import random

augment   = Augment_RGB_torch()
transforms_aug = [method for method in dir(augment) if callable(getattr(augment, method)) if not method.startswith('_')] 

##################################################################################################
class DataLoaderTrain(Dataset):
    def __init__(self, rgb_dir, img_options=None, target_transform=None):
        super(DataLoaderTrain, self).__init__()

        self.target_transform = target_transform
        
        gt_dir = 'groundtruth'
        input_dir = 'input'
        
        clean_files = sorted(os.listdir(os.path.join(rgb_dir, gt_dir)))
        noisy_files = sorted(os.listdir(os.path.join(rgb_dir, input_dir)))
        
        self.clean_filenames = [os.path.join(rgb_dir, gt_dir, x) for x in clean_files if is_png_file(x)]
        self.noisy_filenames = [os.path.join(rgb_dir, input_dir, x)       for x in noisy_files if is_png_file(x)]
        
        self.img_options=img_options

        self.tar_size = len(self.clean_filenames)  # get the size of target

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        clean = torch.from_numpy(np.float32(load_img(self.clean_filenames[tar_index])))
        noisy = torch.from_numpy(np.float32(load_img(self.noisy_filenames[tar_index])))
        
        clean = clean.permute(2,0,1)
        noisy = noisy.permute(2,0,1)

        clean_filename = os.path.split(self.clean_filenames[tar_index])[-1]
        noisy_filename = os.path.split(self.noisy_filenames[tar_index])[-1]

        #Crop Input and Target
        ps = self.img_options['patch_size']
        H = clean.shape[1]
        W = clean.shape[2]
        # r = np.random.randint(0, H - ps) if not H-ps else 0
        # c = np.random.randint(0, W - ps) if not H-ps else 0
        if H-ps==0:
            r=0
            c=0
        else:
            r = np.random.randint(0, H - ps)
            c = np.random.randint(0, W - ps)
        clean = clean[:, r:r + ps, c:c + ps]
        noisy = noisy[:, r:r + ps, c:c + ps]

        apply_trans = transforms_aug[random.getrandbits(3)]

        clean = getattr(augment, apply_trans)(clean)
        noisy = getattr(augment, apply_trans)(noisy)        

        return clean, noisy, clean_filename, noisy_filename

##################################################################################################
class DataLoaderAutoPatch(Dataset):
    def __init__(self, src, img_options, target_transform=True, val=False, c=-1,l=-1,n=-1):
        super(DataLoaderAutoPatch, self).__init__()

        self.target_transform = target_transform
        
        files = sorted(os.listdir(os.path.join(src)))
        
        self.files = [os.path.join(src, x) for x in files if is_numpy_file(x)]

        self.tar_size = len(self.files)  # get the size of target

        self.img_options = img_options
        self.image_size = img_options['image_size']
        self.patch_size = img_options['patch_size']
        self.patches_per_img = (self.image_size*self.image_size)//(self.patch_size*self.patch_size)
        

    def __len__(self):
        return len(self.tar_size)*self.patches_per_img

    def __getitem__(self, index):
        image_index = index//self.patches_per_img
        patch_index = index%self.patches_per_img

        file = self.files[image_index]
        clean = torch.from_numpy(np.float32(load_img(self.file['groundtruth'][patch_index])))
        noisy = torch.from_numpy(np.float32(load_img(self.file['input'][patch_index])))

        if(self.target_transform):
            apply_trans = transforms_aug[random.getrandbits(3)]
            clean = getattr(augment, apply_trans)(clean)
            noisy = getattr(augment, apply_trans)(noisy)        

        return clean, noisy, "{}_{}".format(image_index,patch_index), "{}_{}".format(image_index,patch_index)

##################################################################################################
import os
from glob import glob
import numpy as np
from torch.utils.data import Dataset, DataLoader

class ct_dataset_new(Dataset):
    def __init__(self, patch_dir, img_options=None, train=False):
        super(ct_dataset_new, self).__init__()

        self.train = train
        
        files = natsorted(os.listdir(os.path.join(patch_dir)))
        
        self.files = [os.path.join(patch_dir, x) for x in files if is_numpy_file(x)]

        self.tar_size = len(self.files)  # get the size of target

        self.img_options = img_options

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        file = np.load(self.files[tar_index])
        clean = torch.from_numpy(file['groundtruth'])
        noisy = torch.from_numpy(file['input'])


        filename = os.path.split(self.files[tar_index])[-1]

        if(self.train):
            apply_trans = transforms_aug[random.getrandbits(3)]
            clean = getattr(augment, apply_trans)(clean)
            noisy = getattr(augment, apply_trans)(noisy)

        clean_filename = filename
        noisy_filename = filename

        return clean, noisy, clean_filename, noisy_filename

class ct_dataset(Dataset):
    def __init__(self, mode, load_mode, saved_path, test_patient, patch_n=None, patch_size=None, transform=None):
        assert mode in ['train', 'test'], "mode is 'train' or 'test'"
        assert load_mode in [0,1], "load_mode is 0 or 1"

        input_path = sorted(glob(os.path.join(saved_path, '*_input.npy')))
        target_path = sorted(glob(os.path.join(saved_path, '*_target.npy')))
        self.load_mode = load_mode
        self.patch_n = patch_n
        self.patch_size = patch_size
        self.transform = transform

        if mode == 'train':
            input_ = [f for f in input_path if test_patient not in f]   ## do not use test patient for train
            target_ = [f for f in target_path if test_patient not in f]
            if load_mode == 0: # batch data load
                self.input_ = input_
                self.target_ = target_
            else: # all data load
                self.input_ = [np.load(f) for f in input_]
                self.target_ = [np.load(f) for f in target_]
        else: # mode =='test'
            input_ = [f for f in input_path if test_patient in f]
            target_ = [f for f in target_path if test_patient in f]
            if load_mode == 0:
                self.input_ = input_
                self.target_ = target_
            else:
                self.input_ = [np.load(f) for f in input_]
                self.target_ = [np.load(f) for f in target_]

    def __len__(self):
        return len(self.target_)

    def __getitem__(self, idx):
        input_img, target_img = self.input_[idx], self.target_[idx]
        if self.load_mode == 0:
            input_img, target_img = np.load(input_img), np.load(target_img)
            # input_img, target_img = torch.from_numpy(input_img), torch.from_numpy(target_img)

        if self.transform:
            input_img = self.transform(input_img)
            target_img = self.transform(target_img)

        if self.patch_size:
            input_patches, target_patches = get_patch(input_img,
                                                      target_img,
                                                      self.patch_n,
                                                      self.patch_size)
            return (input_patches, target_patches, "placeholder", "placeholder")
        else:
            return (torch.from_numpy(input_img),torch.from_numpy(target_img), "placeholder", "placeholder")


def get_patch(full_input_img, full_target_img, patch_n, patch_size):
    assert full_input_img.shape == full_target_img.shape
    patch_input_imgs = []
    patch_target_imgs = []
    h, w = full_input_img.shape
    new_h, new_w = patch_size, patch_size
    if patch_size == h:    ## if same sa original image return original image
        return full_input_img, full_target_img
    for _ in range(patch_n//2):  #//2 1/2for half original kept, for data augmentation
        top = np.random.randint(0, h-new_h)
        left = np.random.randint(0, w-new_w)
        patch_input_img = full_input_img[top:top+new_h, left:left+new_w]
        patch_target_img = full_target_img[top:top+new_h, left:left+new_w]
        #print('patch shape:',patch_input_img.shape)
        
        ## original image send, keep the original image first
        patch_input_imgs.append(torch.from_numpy(patch_input_img))
        patch_target_imgs.append(torch.from_numpy(patch_target_img))
        
        ## data augment 2/2
        tmp = np.random.randint(1,8)
        apply_trans = transforms_aug[random.getrandbits(3)]
        patch_input_img = getattr(augment, apply_trans)(torch.from_numpy(patch_input_img))
        patch_target_img = getattr(augment, apply_trans)(torch.from_numpy(patch_target_img)) 

        patch_input_imgs.append(patch_input_img)
        patch_target_imgs.append(patch_target_img)
        
    return torch.stack(patch_input_imgs),torch.stack(patch_target_imgs)


# =============================================================================
# def get_loader(mode='train', load_mode=0,
#                saved_path=None, test_patient='L506',
#                patch_n=None, patch_size=None,
#                transform=None, batch_size=32, num_workers=6):
#     dataset_ = ct_dataset(mode, load_mode, saved_path, test_patient, patch_n, patch_size, transform)
#     data_loader = DataLoader(dataset=dataset_, batch_size=batch_size, shuffle=True, num_workers=num_workers)
#     return data_loader
# =============================================================================

def get_loader(mode='train', load_mode=0,
               saved_path=None, test_patient='L506',
               patch_n=None, patch_size=None,
               transform=None, batch_size=32, shuffle=True,num_workers=6):
    dataset_ = ct_dataset(mode, load_mode, saved_path, test_patient, patch_n, patch_size, transform)
    data_loader = DataLoader(dataset=dataset_, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return data_loader
##################################################################################################
class DataLoaderDicom(Dataset):
    def __init__(self, patch_dir, img_options=None, target_transform=None):
        super(DataLoaderDicom, self).__init__()

        self.target_transform = target_transform
        
        
        files = sorted(os.listdir(os.path.join(patch_dir)))
        
        self.files = [os.path.join(patch_dir, x) for x in files if is_numpy_file(x)]

        self.tar_size = len(self.files)  # get the size of target

        self.img_options = img_options

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        file = np.load(self.files[tar_index])
        clean = torch.from_numpy(file['groundtruth'])
        noisy = torch.from_numpy(file['input'])
        
        # To change the array to the form of CxHxW
        # clean = clean.permute(2,0,1)
        # noisy = noisy.permute(2,0,1)

        filename = os.path.split(self.files[tar_index])[-1]

        apply_trans = transforms_aug[random.getrandbits(3)]
        clean = getattr(augment, apply_trans)(clean)
        noisy = getattr(augment, apply_trans)(noisy)     

        clean_filename = filename
        noisy_filename = filename   

        return clean, noisy, clean_filename, noisy_filename

##################################################################################################

class DataLoaderDicomVal(Dataset):
    def __init__(self, patch_dir, img_options=None, target_transform=None):
        super(DataLoaderDicomVal, self).__init__()

        self.target_transform = target_transform
        
        files = sorted(os.listdir(os.path.join(patch_dir)))
        
        self.files = [os.path.join(patch_dir, x) for x in files if is_numpy_file(x)]

        self.tar_size = len(self.files)  # get the size of target

        self.img_options = img_options

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        file = np.load(self.files[tar_index])
        clean = torch.from_numpy(file['groundtruth'])
        noisy = torch.from_numpy(file['input'])

        filename = os.path.split(self.files[tar_index])[-1]   

        clean_filename = filename
        noisy_filename = filename   

        return clean, noisy, clean_filename, noisy_filename

##################################################################################################

class DataLoaderTrain_Gaussian(Dataset):
    def __init__(self, rgb_dir, noiselevel=5, img_options=None, target_transform=None):
        super(DataLoaderTrain_Gaussian, self).__init__()

        self.target_transform = target_transform
        #pdb.set_trace()
        clean_files = sorted(os.listdir(rgb_dir))
        #noisy_files = sorted(os.listdir(os.path.join(rgb_dir, 'input')))
        #clean_files = clean_files[0:83000]
        #noisy_files = noisy_files[0:83000]
        self.clean_filenames = [os.path.join(rgb_dir, x) for x in clean_files if is_png_file(x)]
        #self.noisy_filenames = [os.path.join(rgb_dir, 'input', x)       for x in noisy_files if is_png_file(x)]
        self.noiselevel = noiselevel
        self.img_options=img_options

        self.tar_size = len(self.clean_filenames)  # get the size of target
        print(self.tar_size)
    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        #print(self.clean_filenames[tar_index])
        clean = np.float32(load_img(self.clean_filenames[tar_index]))
        #noisy = torch.from_numpy(np.float32(load_img(self.noisy_filenames[tar_index])))
        # noiselevel = random.randint(5,20)
        noisy = clean + np.float32(np.random.normal(0, self.noiselevel, np.array(clean).shape)/255.)
        noisy = np.clip(noisy,0.,1.)
        
        clean = torch.from_numpy(clean)
        noisy = torch.from_numpy(noisy)

        clean = clean.permute(2,0,1)
        noisy = noisy.permute(2,0,1)

        clean_filename = os.path.split(self.clean_filenames[tar_index])[-1]
        noisy_filename = os.path.split(self.clean_filenames[tar_index])[-1]

        #Crop Input and Target
        ps = self.img_options['patch_size']
        H = clean.shape[1]
        W = clean.shape[2]
        r = np.random.randint(0, H - ps)
        c = np.random.randint(0, W - ps)
        clean = clean[:, r:r + ps, c:c + ps]
        noisy = noisy[:, r:r + ps, c:c + ps]

        apply_trans = transforms_aug[random.getrandbits(3)]

        clean = getattr(augment, apply_trans)(clean)
        noisy = getattr(augment, apply_trans)(noisy)

        return clean, noisy, clean_filename, noisy_filename
##################################################################################################
class DataLoaderVal(Dataset):
    def __init__(self, rgb_dir, target_transform=None):
        super(DataLoaderVal, self).__init__()

        self.target_transform = target_transform

        gt_dir = 'groundtruth'
        input_dir = 'input'
        
        clean_files = sorted(os.listdir(os.path.join(rgb_dir, gt_dir)))
        noisy_files = sorted(os.listdir(os.path.join(rgb_dir, input_dir)))


        self.clean_filenames = [os.path.join(rgb_dir, gt_dir, x) for x in clean_files if is_png_file(x)]
        self.noisy_filenames = [os.path.join(rgb_dir, input_dir, x) for x in noisy_files if is_png_file(x)]
        

        self.tar_size = len(self.clean_filenames)  

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        

        clean = torch.from_numpy(np.float32(load_img(self.clean_filenames[tar_index])))
        noisy = torch.from_numpy(np.float32(load_img(self.noisy_filenames[tar_index])))
        
        clean_filename = os.path.split(self.clean_filenames[tar_index])[-1]
        noisy_filename = os.path.split(self.noisy_filenames[tar_index])[-1]

        clean = clean.permute(2,0,1)
        noisy = noisy.permute(2,0,1)

        return clean, noisy, clean_filename, noisy_filename

##################################################################################################

class DataLoaderTest(Dataset):
    def __init__(self, rgb_dir, target_transform=None):
        super(DataLoaderTest, self).__init__()

        self.target_transform = target_transform

        noisy_files = sorted(os.listdir(os.path.join(rgb_dir, 'input')))


        self.noisy_filenames = [os.path.join(rgb_dir, 'input', x) for x in noisy_files if is_png_file(x)]
        

        self.tar_size = len(self.noisy_filenames)  

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        

        noisy = torch.from_numpy(np.float32(load_img(self.noisy_filenames[tar_index])))
                
        noisy_filename = os.path.split(self.noisy_filenames[tar_index])[-1]

        noisy = noisy.permute(2,0,1)

        return noisy, noisy_filename


##################################################################################################

class DataLoaderTestSR(Dataset):
    def __init__(self, rgb_dir, target_transform=None):
        super(DataLoaderTestSR, self).__init__()

        self.target_transform = target_transform

        LR_files = sorted(os.listdir(os.path.join(rgb_dir)))


        self.LR_filenames = [os.path.join(rgb_dir, x) for x in LR_files if is_png_file(x)]
        

        self.tar_size = len(self.LR_filenames)  

    def __len__(self):
        return self.tar_size

    def __getitem__(self, index):
        tar_index   = index % self.tar_size
        

        LR = torch.from_numpy(np.float32(load_img(self.LR_filenames[tar_index])))
                
        LR_filename = os.path.split(self.LR_filenames[tar_index])[-1]

        LR = LR.permute(2,0,1)

        return LR, LR_filename
