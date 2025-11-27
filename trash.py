
# Import required modules
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
  
# Load image
np_file1 = np.load('35_ted.npz')
image_gt = np_file1['groundtruth']
image_clean = np_file1['restored']
image_noisy = np_file1['noisy']

VMAX=240
VMIN = -160
image_gt = image_gt- VMIN
image_clean = image_clean- VMIN
image_noisy = image_noisy- VMIN
# dpi=80
# figsize = 512 / float(dpi), 512 / float(dpi)
# fig = plt.figure(figsize=figsize)
# ax = fig.add_axes([0, 0, 1, 1])

# ax.imshow(image_clean,cmap='gray',vmin=0,vmax=VMAX-VMIN)
# ax.axis('off')

# plt.show()

# img = cv2.imread("noise.png")
# print(img.shape)
# im=cv2.rectangle(img,(190,350), (290,250),(0,0,255),2)
# im=cv2.rectangle(image_clean,(270,230), (370,120),(255,0,0),2)#mark1
# im=cv2.rectangle(img,(400,230), (500,120),(255,0,0),2)#mark2


# cr=image_clean[250:350,190:290]
# cv2.imwrite("noise_zoom.png",cr)
cr=image_clean[20:100,320:400]#mark2
# cr=image_clean[120:230,271:370]

# # imgResize=cv2.resize(cr,(312,312)) #resized to given lenght and height
# # cv2.imshow('output',img)
# # cv2.imshow('cr',cr)
# np.save('mark1_ted', cr)
# # cv2.waitKey(0)
dpi=80
figsize = 512 / float(dpi), 512 / float(dpi)
fig = plt.figure(figsize=figsize)
ax = fig.add_axes([0, 0, 1, 1])

ax.imshow(cr,cmap='gray',vmin=0,vmax=255)
ax.axis('off')

plt.show()

# Display the image
# ax.imshow(im)

# Create a Rectangle patch
# rect = patches.Rectangle((320, 100), 80, 80, linewidth=3, edgecolor='r', facecolor='none')
# rect = patches.Rectangle((215, 100), 80, 80, linewidth=3, edgecolor='r', facecolor='none')


# Add the patch to the Axes
# ax.add_patch(rect)

# plt.show()