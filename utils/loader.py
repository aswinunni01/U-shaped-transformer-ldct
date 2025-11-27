import os

from dataset import DataLoaderAutoPatch, DataLoaderTrain, DataLoaderDicom, DataLoaderVal, DataLoaderTest, DataLoaderTestSR
def get_training_data(rgb_dir, img_options):
    assert os.path.exists(rgb_dir)
    return DataLoaderTrain(rgb_dir, img_options, None)

def get_training_data_auto_patch(src, image_size, patch_size, c=-1,l=-1,n=-1):
    return DataLoaderAutoPatch(src,image_size,patch_size,True,False,c,l,n)

def get_validation_data_auto_patch(src, image_size, patch_size, c=-1,l=-1,n=-1):
    return DataLoaderAutoPatch(src,image_size,patch_size,False,True,c,l,n)

def get_training_data_dicom(patch_dir,img_options):
    assert os.path.exists(patch_dir)
    return DataLoaderDicom(patch_dir,img_options,None)

def get_validation_data_dicom(patch_dir,img_options):
    assert os.path.exists(patch_dir)
    return DataLoaderDicom(patch_dir,img_options,None)

def get_validation_data(rgb_dir):
    assert os.path.exists(rgb_dir)
    return DataLoaderVal(rgb_dir, None)


def get_test_data(rgb_dir):
    assert os.path.exists(rgb_dir)
    return DataLoaderTest(rgb_dir, None)


def get_test_data_SR(rgb_dir):
    assert os.path.exists(rgb_dir)
    return DataLoaderTestSR(rgb_dir, None)