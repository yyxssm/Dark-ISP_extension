import os
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from mmengine.model import BaseModule
from typing import Any, Callable, List, Optional, Type, Union

def conv7x7(in_planes: int, out_planes: int, stride: int = 3, groups: int = 1, padding: int = 3, dilation: int = 1) -> nn.Conv2d:
    """7x7 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=7, stride=stride, padding=padding, groups=groups, bias=False, dilation=dilation)

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, padding: int = 1, dilation: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=padding, groups=groups, bias=False, dilation=dilation)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

# The 1-st Model-level Adapter Generation 
class LED_Adapeter(BaseModule):
    def __init__(self, in_c=3, in_dim=24, w_lut=True):
        super(LED_Adapeter, self).__init__()
        self.conv_1 = conv3x3(in_c, in_c, 2)
        self.conv_2 = conv3x3(in_c, in_c, 2)
        self.conv_3 = conv3x3(in_c, in_c, 2)
        
        self.uni_conv = conv7x7(3*in_c, in_dim, 2, padding=3)
        
        self.res_1 = BasicBlock(inplanes=in_dim, planes=in_dim)
        self.res_2 = BasicBlock(inplanes=in_dim, planes=in_dim)

    def forward(self, IMGS):
        
        adapter = torch.cat([self.conv_1(IMGS[2]), self.conv_2(IMGS[1]),
                             self.conv_3(IMGS[0])], dim=1)
        
        adapter = self.uni_conv(adapter)
        adapter = self.res_1(adapter) # Residual Block 1 
        adapter = self.res_2(adapter) # Residual Block 2
        return adapter

# The 1-st Model-level Adapter Generation 
class Channel_Spatial_Adapter(BaseModule):
    def __init__(self, in_c=3, in_dim=64, num_fea=3, down_dim=256):
        super(Channel_Spatial_Adapter, self).__init__()
        self.num_fea = num_fea
        self.weights = nn.ParameterList([self.initial_weights() for _ in range(self.num_fea)])
        self.biases = nn.ParameterList([self.initial_bias() for _ in range(self.num_fea)])

        self.in_c = in_c
        self.down_map = nn.Sequential(
            conv7x7(in_c, in_dim, 2, padding=3),
            nn.Conv2d(in_dim, down_dim, kernel_size=(1,1), stride=(1,1)),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Sigmoid()
        )
        
        # 
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_c, in_c, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_c, in_c, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # 
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(in_c, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, IMGS):
        x = IMGS[0]
        b, c, h, w = x.shape
        mix = torch.zeros_like(x, dtype=torch.float32)
        for i in range(len(IMGS)):
            mix += IMGS[i] * self.weights[i] + self.biases[i]

        # 
        c_map = self.channel_attention(mix)
        c_att = mix * c_map
        
        # 
        spatial_map = self.spatial_attention(x)
        spatial_att = mix * spatial_map

        x = x + c_att + spatial_att
        spatial_map = self.down_map(spatial_map.repeat(1, self.in_c, 1, 1))
        c_map = self.down_map(c_map.repeat(1, 1, h, w))
        
        return x, c_map, spatial_map
    
    def initial_bias(self):
        return nn.Parameter(torch.tensor([0.0]), requires_grad=True)

    def initial_weights(self):
        return nn.Parameter(torch.tensor([1.0]), requires_grad=True)

class Attention_Merge(BaseModule):
    def __init__(self, in_fea, out_fea=None, return_map=True):
        super(Attention_Merge, self).__init__()

        self.return_map = return_map
        if self.return_map:
            self.down_map = nn.Sequential(
            nn.Conv2d(in_fea, out_fea, kernel_size=(1, 1), stride=(2, 2), bias=False),
            nn.Sigmoid())
        
    def forward(self, fea, c_map, spatial_map):
        fea_out = fea + fea * c_map + fea * spatial_map
        if self.return_map: # return adapter for next level
            c_map = self.down_map(c_map)
            spatial_map = self.down_map(spatial_map)
            return fea_out, c_map, spatial_map
        else:
            return fea_out, None, None


# Feature Merge Block
class Merge_block(BaseModule):
    def __init__(self, fea_c, ada_c, ust_c, mid_c, return_ada=True):
        super(Merge_block, self).__init__()

        # self.conv_1 = conv1x1(fea_c+ada_c+ust_c, mid_c, 1)
        self.conv_1 = conv1x1(fea_c+ada_c+ust_c, mid_c, 1)
        self.conv_2 = conv1x1(mid_c, fea_c, 1)
        self.return_ada = return_ada
        if self.return_ada:
            self.conv_3 = nn.Sequential(
                conv3x3(mid_c, ada_c*2, stride=2),
                nn.Sigmoid())
        
    def forward(self, fea, adapter, ustage=None, ratio=1.0):

        res = fea
        fea = torch.cat([fea, adapter, ustage], dim=1)
        # fea = torch.cat([fea, adapter], dim=1)
        
        fea = self.conv_1(fea)
        ada = self.conv_2(fea)
        fea_out = ratio*ada + res
        
        if self.return_ada: # return adapter for next level
            ada = self.conv_3(fea)
            return fea_out, ada
        
        else:
            return fea_out, None


class Weight_Map(BaseModule):
    def __init__(self, in_c, out_c):
        super(Weight_Map, self).__init__()

        self.channel_att_block = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_c, out_c, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_att_block = nn.Sequential(
            nn.Conv2d(in_c, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        self.conv = nn.Conv2d(out_c, out_c, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x, h):
        input = torch.cat([x,h], dim=1)
        chan_map = self.channel_att_block(input)
        spat_map = self.spatial_att_block(input)
        weight = self.conv(chan_map + spat_map)
        weight = self.sigmoid(weight)
        return weight

class Image_GRU(BaseModule):
    def __init__(self, img_c=3):
        super(Image_GRU, self).__init__()

        self.r = Weight_Map(in_c=img_c*2, out_c=img_c)
        self.z = Weight_Map(in_c=img_c*2, out_c=img_c)
        self.h = nn.Sequential(
            nn.Conv2d(img_c*2, img_c, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, x, h):
        r = self.r(x, h)
        z = self.z(x, h)
        h_ = self.h(torch.cat([x,h*r], dim=1))
        h = (1 - z) * h + z * h_
        return h

class Map_Generate(BaseModule):
    def __init__(self, img_c=3, in_dim=64, down_dim=256):
        super(Map_Generate, self).__init__()

        self.gru = Image_GRU(img_c)
        self.map = nn.Sequential(
            nn.Conv2d(img_c, img_c, 1),
            nn.Sigmoid()
        )
        self.down_map = nn.Sequential(
            conv7x7(img_c, in_dim, 2, padding=3),
            nn.Conv2d(in_dim, down_dim, kernel_size=(1,1), stride=(1,1)),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, IMGS):
        x_l = IMGS[0]
        loc_mem = torch.zeros_like(x_l)

        for img in IMGS:
            h = self.gru(img, loc_mem)
        map = self.map(h)
        x_l = x_l * map
        map = self.down_map(map)

        return x_l, map

        
class Map_Merge(BaseModule):
    def __init__(self, in_fea, out_fea=None, return_map=True):
        super(Map_Merge, self).__init__()

        self.return_map = return_map
        if self.return_map:
            self.down_map = nn.Sequential(
            nn.Conv2d(in_fea, out_fea, kernel_size=2, stride=2),
            nn.Sigmoid())
        
    def forward(self, fea, map):
        fea_out = fea + fea * map
        if self.return_map: # return adapter for next level
            map = self.down_map(map)
            return fea_out, map
        else:
            return fea_out, None

if __name__ == "__main__":
    
    model_adapter = LED_Adapeter(in_c=3, w_lut=True)
    print(sum(param.numel() for param in model_adapter.parameters()))
    IMGS = [torch.randn(2,3,416,608), torch.randn(2,3,416,608), torch.randn(2,3,416,608), torch.randn(2,3,416,608)]
    adapter = model_adapter(IMGS)

    fea_1 = torch.randn(2, 256, 104, 152)
    fea_2 = torch.randn(2 ,512, 52, 76)
    fea_3 = torch.randn(2, 1024, 26, 38)

    merge_1 = Merge_block(fea_c=256, ada_c=24, mid_c=64, return_ada=True)
    merge_2 = Merge_block(fea_c=512, ada_c=48, mid_c=64, return_ada=True)
    merge_3 = Merge_block(fea_c=1024, ada_c=96, mid_c=128, return_ada=False)
    
    print(sum(param.numel() for param in merge_1.parameters())+
         sum(param.numel() for param in merge_2.parameters())+
         sum(param.numel() for param in merge_3.parameters()))
    
    fea_out_1, adapter = merge_1(fea_1, adapter)
    
    fea_out_2, adapter = merge_2(fea_2, adapter)
    
    fea_out_3, adapter = merge_3(fea_3, adapter)