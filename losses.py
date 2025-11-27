from pytorch_wavelets import DWTForward, DWTInverse
import torch
import torch.nn as nn
import torch.nn.functional as F
import utils
from torchvision import models, transforms
import kornia as K
from torch.nn.modules.loss import _Loss
def tv_loss(x, beta = 0.5, reg_coeff = 5):
    '''Calculates TV loss for an image `x`.
        
    Args:
        x: image, torch.Variable of torch.Tensor
        beta: See https://arxiv.org/abs/1412.0035 (fig. 2) to see effect of `beta` 
    '''
    dh = torch.pow(x[:,:,:,1:] - x[:,:,:,:-1], 2)
    dw = torch.pow(x[:,:,1:,:] - x[:,:,:-1,:], 2)
    a,b,c,d=x.shape
    return reg_coeff*(torch.sum(torch.pow(dh[:, :, :-1] + dw[:, :, :, :-1], beta))/(a*b*c*d))

class TVLoss(nn.Module):
    def __init__(self, tv_loss_weight=1):
        super(TVLoss, self).__init__()
        self.tv_loss_weight = tv_loss_weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self.tensor_size(x[:, :, 1:, :])
        count_w = self.tensor_size(x[:, :, :, 1:])
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.tv_loss_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    @staticmethod
    def tensor_size(t):
        return t.size()[1] * t.size()[2] * t.size()[3]



class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""

    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        # loss = torch.sum(torch.sqrt(diff * diff + self.eps))
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))
        return loss

class SSIMLoss(nn.Module):
    """SSIM Loss"""

    def __init__(self, eps=1e-3, ssim_weight=100):
        super(SSIMLoss, self).__init__()
        self.eps = eps
        self.ssim_weight = ssim_weight
        

    def forward(self, x, y):
        diff = x - y
        # loss = torch.sum(torch.sqrt(diff * diff + self.eps))
        ssim_loss = 1 - utils.compute_SSIM(x,y,1).item()
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))+ssim_loss*self.ssim_weight + self.eps*self.eps
        return loss

class WaveletLoss(nn.Module):
    """
    Wavelets as a loss function
    """

    def __init__(self, eps=1e-3):
        super(WaveletLoss, self).__init__()
        self.eps = eps
    
    def forward(self, x, y):
        #64x1x64x64
        dwt = DWTForward(J=3, wave='db1', mode='zero').cuda()
        # coeffs_x = .dwt2(x,'db1')
        # coeffs_y = pywt.dwt2(y,'db1')
# torch.mean(torch.sqrt((diff * diff)
        x_LL,x_LH = dwt(x)
        y_LL,y_LH = dwt(y)
        diff1 = x_LL - y_LL
        loss = diff1*diff1
        # count = torch.numel(loss)
        loss = torch.sum(loss)
        for i,a in enumerate(x_LH):
            diff = x_LH[i]-y_LH[i]
            diff = diff * diff
            # count+=torch.numel(diff)
            loss+=torch.sum(diff)
        # loss = torch.sqrt((loss + self.eps)/count).float()
        loss = torch.mean(torch.sqrt(loss))
        print(x.dtype)
        print(x_LL.dtype)
        print(loss.dtype)
        return loss

class KLDivLoss(nn.Module):
    def __init__(self,eps=1e-3):
        super(KLDivLoss,self).__init__()
        self.eps = eps
    
    def forward(self,x,y):
        x_log=torch.log_softmax(x,dim=1)
        y_log=torch.log_softmax(y,dim=1)

        criterion = nn.KLDivLoss()
        diff = x - y
        loss = criterion(x_log,y_log)+torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps))) 
        return loss


class MultiMetricLoss(nn.Module):
    """SSIM Loss + Charbonizer"""

    def __init__(self, eps=1e-3, ssim_weight=100):
        super(MultiMetricLoss, self).__init__()
        self.eps = eps
        self.ssim_weight = ssim_weight
        

    def forward(self, x, y):
        diff = x - y
        ssim_loss = 1 - utils.compute_SSIM(x,y,1).item()
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))+ssim_loss*self.ssim_weight + self.eps*self.eps
        return loss


class L_spa(nn.Module):

    def __init__(self):
        super(L_spa, self).__init__()
        # print(1)kernel = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
        kernel_left = torch.FloatTensor( [[0,0,0],[-1,1,0],[0,0,0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_right = torch.FloatTensor( [[0,0,0],[0,1,-1],[0,0,0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_up = torch.FloatTensor( [[0,-1,0],[0,1, 0 ],[0,0,0]]).cuda().unsqueeze(0).unsqueeze(0)
        kernel_down = torch.FloatTensor( [[0,0,0],[0,1, 0],[0,-1,0]]).cuda().unsqueeze(0).unsqueeze(0)
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        self.pool = nn.AvgPool2d(4)
    def forward(self, org , enhance ):
        b,c,h,w = org.shape

        org_mean = torch.mean(org,1,keepdim=True)
        enhance_mean = torch.mean(enhance,1,keepdim=True)

        org_pool =  self.pool(org_mean)			
        enhance_pool = self.pool(enhance_mean)	

        weight_diff =torch.max(torch.FloatTensor([1]).cuda() + 10000*torch.min(org_pool - torch.FloatTensor([0.3]).cuda(),torch.FloatTensor([0]).cuda()),torch.FloatTensor([0.5]).cuda())
        E_1 = torch.mul(torch.sign(enhance_pool - torch.FloatTensor([0.5]).cuda()) ,enhance_pool-org_pool)


        D_org_letf = F.conv2d(org_pool , self.weight_left, padding=1)
        D_org_right = F.conv2d(org_pool , self.weight_right, padding=1)
        D_org_up = F.conv2d(org_pool , self.weight_up, padding=1)
        D_org_down = F.conv2d(org_pool , self.weight_down, padding=1)

        D_enhance_letf = F.conv2d(enhance_pool , self.weight_left, padding=1)
        D_enhance_right = F.conv2d(enhance_pool , self.weight_right, padding=1)
        D_enhance_up = F.conv2d(enhance_pool , self.weight_up, padding=1)
        D_enhance_down = F.conv2d(enhance_pool , self.weight_down, padding=1)

        D_left = torch.pow(D_org_letf - D_enhance_letf,2)
        D_right = torch.pow(D_org_right - D_enhance_right,2)
        D_up = torch.pow(D_org_up - D_enhance_up,2)
        D_down = torch.pow(D_org_down - D_enhance_down,2)
        E = (D_left + D_right + D_up +D_down)
        # E = 25*(D_left + D_right + D_up +D_down)

        return E
class L_exp(nn.Module):

    def __init__(self,patch_size,mean_val):
        super(L_exp, self).__init__()
        # print(1)
        self.pool = nn.AvgPool2d(patch_size)
        self.mean_val = mean_val
    def forward(self, x ):

        b,c,h,w = x.shape
        x = torch.mean(x,1,keepdim=True)
        mean = self.pool(x)

        d = torch.mean(torch.pow(mean- torch.FloatTensor([self.mean_val] ).cuda(),2))
        return d
        
class L_TV(nn.Module):
    def __init__(self,TVLoss_weight=1):
        super(L_TV,self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h =  (x.size()[2]-1) * x.size()[3]
        count_w = x.size()[2] * (x.size()[3] - 1)
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
        return self.TVLoss_weight*2*(h_tv/count_h+w_tv/count_w)/batch_size


class VGGLoss(nn.Module):
    """Computes the VGG perceptual loss between two batches of images.
    The input and target must be 4D tensors with three channels
    ``(B, 3, H, W)`` and must have equivalent shapes. Pixel values should be
    normalized to the range 0–1.
    The VGG perceptual loss is the mean squared difference between the features
    computed for the input and target at layer :attr:`layer` (default 8, or
    ``relu2_2``) of the pretrained model specified by :attr:`model` (either
    ``'vgg16'`` (default) or ``'vgg19'``).
    If :attr:`shift` is nonzero, a random shift of at most :attr:`shift`
    pixels in both height and width will be applied to all images in the input
    and target. The shift will only be applied when the loss function is in
    training mode, and will not be applied if a precomputed feature map is
    supplied as the target.
    :attr:`reduction` can be set to ``'mean'``, ``'sum'``, or ``'none'``
    similarly to the loss functions in :mod:`torch.nn`. The default is
    ``'mean'``.
    :meth:`get_features()` may be used to precompute the features for the
    target, to speed up the case where inputs are compared against the same
    target over and over. To use the precomputed features, pass them in as
    :attr:`target` and set :attr:`target_is_features` to :code:`True`.
    Instances of :class:`VGGLoss` must be manually converted to the same
    device and dtype as their inputs.
    """

    models = {'vgg16': models.vgg16, 'vgg19': models.vgg19}

    def __init__(self, model='vgg16', layer=8, shift=0, reduction='mean'):
        super().__init__()
        self.shift = shift
        self.reduction = reduction
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])
        self.model = self.models[model](pretrained=True).features[:layer+1]
        self.model.eval()
        self.model.requires_grad_(False)

    def get_features(self, input):
        return self.model(self.normalize(input))

    def train(self, mode=True):
        self.training = mode

    def forward(self, input, target, target_is_features=False):
        if target_is_features:
            input_feats = self.get_features(input)
            target_feats = target
        else:
            sep = input.shape[0]
            batch = torch.cat([input, target])
            if self.shift and self.training:
                padded = F.pad(batch, [self.shift] * 4, mode='replicate')
                batch = transforms.RandomCrop(batch.shape[2:])(padded)
            feats = self.get_features(batch)
            input_feats, target_feats = feats[:sep], feats[sep:]
        return F.mse_loss(input_feats, target_feats, reduction=self.reduction)


class EdgeLoss(nn.Module):
    """Edge Loss"""

    def __init__(self, eps=1e-3, edge_weight=100):
        super(EdgeLoss, self).__init__()
        self.eps = eps
        self.edge_weight = edge_weight

    def forward(self, x, y):
        # https://kornia.readthedocs.io/en/latest/_modules/kornia/filters/laplacian.html
        # https://kornia-tutorials.readthedocs.io/en/latest/filtering_edges.html
        x_laplace: torch.Tensor = K.filters.laplacian(x, kernel_size=1)
        x_lap = 1. - x_laplace.clamp(0., 1.)
        y_laplace: torch.Tensor = K.filters.laplacian(y, kernel_size=1)
        y_lap = 1. - y_laplace.clamp(0., 1.)

        diff = x_lap - y_lap
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))
        return loss

class ResNet50FeatureExtractor(nn.Module):

    def __init__(self, blocks=[1, 2, 3, 4], pretrained=False, progress=True, **kwargs):
        super(ResNet50FeatureExtractor, self).__init__()
        self.model = models.resnet50(pretrained, progress, **kwargs)
        del self.model.avgpool
        del self.model.fc
        self.blocks = blocks

    def forward(self, x):
        feats = list()

        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        if 1 in self.blocks:
            feats.append(x)

        x = self.model.layer2(x)
        if 2 in self.blocks:
            feats.append(x)

        x = self.model.layer3(x)
        if 3 in self.blocks:
            feats.append(x)

        x = self.model.layer4(x)
        if 4 in self.blocks:
            feats.append(x)

        return feats

## Compound Loss - RESNET, MSE - EDCNN Paper ##
class CompoundLoss(_Loss):
    # Input should be tensor of shape [batch_size x 1 x w x h] Eg. [64 x 1 x 512 x 512]
    # resnet_weight from EDCNN paper is 0.01

    def __init__(self, blocks=[1, 2, 3, 4], mse_weight=1, resnet_weight=0.01):
        super(CompoundLoss, self).__init__()

        self.mse_weight = mse_weight
        self.resnet_weight = resnet_weight

        self.blocks = blocks
        self.model = ResNet50FeatureExtractor(pretrained=True)

        if torch.cuda.is_available():
            self.model = self.model.cuda()
        self.model.eval()

        self.criterion = nn.MSELoss()

    def forward(self, input, target):
        loss_value = 0

        input_feats = self.model(torch.cat([input, input, input], dim=1))
        target_feats = self.model(torch.cat([target, target, target], dim=1))
        feats_num = len(self.blocks)
        for idx in range(feats_num):
            loss_value += self.criterion(input_feats[idx], target_feats[idx])
        loss_value /= feats_num

        loss = self.mse_weight * self.criterion(input, target) + self.resnet_weight * loss_value

        return loss

# class MultiLoss(_Loss):
#     def __init__(self):
#         super(MultiLoss, self).__init__()
#         self.multiMetricLoss = MultiMetricLoss()
#         self.edgeLoss = EdgeLoss()
        
#         if(torch.cuda.is_available()):
#             self.multiMetricLoss = self.multiMetricLoss.cuda()
#             self.edgeLoss = self.edgeLoss.cuda()

#         self.multiMetricLoss.eval()
#         self.edgeLoss.eval()
           
#     def forward(self, input, target):
#         loss = 0
#         loss += self.multiMetricLoss(input, target)
#         loss += self.edgeLoss(input, target)
           
#         return loss
               
    
# def getLossFunction(name):
#     if name == 'ssim':
#         criterion = SSIMLoss().cuda()

#     elif name == 'wavelet':
#         criterion = WaveletLoss().cuda()

#     elif name == 'KLDiv':
#         criterion = KLDivLoss().cuda()

#     elif name == 'MultiLoss':
#         criterion = MultiMetricLoss().cuda()

#     elif name == 'EdgeLoss':
#         criterion = EdgeLoss().cuda()

#     elif name == 'zero-dce':
#         criterion = None

#     elif name == 'ms_ssim_char':
#         criterion = None

#     elif name=='vgg':
#         criterion=None

#     elif name =='compound':
#         criterion = CompoundLoss().cuda()

#     else:
#         criterion = CharbonnierLoss().cuda()
        
#     return criterion
    
    
