# Final Project Codes

## Installing Libraries
Run `pip install -r requirements.txt` to install the required libraries

## Options 

## Patch Generation
Run the following code to generate the patches
The dataset we have used can be downloaded from [https://www.kaggle.com/abhishekpjiju/training-image-data](https://www.kaggle.com/abhishekpjiju/training-image-data)

```bash
python3 /kaggle/temp/Uformer/generate_patches_mayo.py --src_dir ../input/training-image-data/Training_Image_Data --patch_dir /kaggle/temp/train --random --num_patches 1 --num_cores 1 --use_hu --normalize --ps 256
```

Run the following code to generate the validation patches
```bash
python3 /kaggle/temp/Uformer/generate_patches_mayo.py --src_dir ../input/training-image-data/Training_Image_Data --patch_dir /kaggle/temp/val --val  --num_cores 1 --use_hu --normalize --no_patch
```
The `--src_dir`, `--patch_dir` arguments must be changed to the corresponding directories

## Training the model
All the command line options for training which can be changed can be seen in the `options.py` file

The below code can be used to start the training of a new model
```bash
python3 /kaggle/temp/Uformer/train.py --arch Uformer32Ch1 --batch_size 4 --gpu '0' \
    --train_ps 256 --train_dir /kaggle/temp/train --env Ch1 \
    --val_dir /kaggle/temp/val  --save_dir /kaggle/working/output \
    --warmup --nepoch 28 --dicom_new
```
The below code is used to resume the training
```bash
python3 /kaggle/temp/Uformer/train.py --arch Uformer32Ch1 --batch_size 4 --gpu '0' \
    --train_ps 256 --train_dir /kaggle/temp/train --env Ch1 \
    --val_dir /kaggle/temp/val --save_dir /kaggle/working/output \
    --resume --pretrain_weights ../location/of/model.pth --nepoch 175 --dicom_new
```

## Testing the model
Generate Patches for testing
```bash 
python /kaggle/temp/Uformer/generate_patches_mayo.py --src_dir ../input/training-image-data/Training_Image_Data --patch_dir /kaggle/temp/val --val --ps 256 --num_cores 1 --normalize --use_hu
```
Run the model and save output in `--result_dir`
```bash
python /kaggle/temp/Uformer/test_run.py --result_dir /kaggle/working/best --patch_dir /kaggle/temp/val --arch Uformer32Ch1 --weights ../input/patch64epoch74/model_latest.pth --train_ps 64  --val
```