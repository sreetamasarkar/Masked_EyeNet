#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The training script to train eye segmentation network.
The training options are in opt.py file

originally written by RITnet @author: aayush

modified by Yu Feng
@author: Yu Feng
"""

from models import model_dict
from torch.utils.data import DataLoader 
from dataset import IrisDataset
import torch
from utils import mIoU, CrossEntropyLoss2d, total_metric, get_nparams, Logger, \
                  GeneralizedDiceLoss,SurfaceLoss
import numpy as np
from dataset import transform
from opt import parse_args
import os
from utils import get_predictions
from tqdm import tqdm
import matplotlib.pyplot as plt
from region_mask_network_vit import ViT, interpolate_pos_embed
from functools import partial
import time
#%%

def accuracy(loader, model, region_mask_model):
    ious = []   
    sparsities = [] 
    model_times = []
    mask_generation_times = []
    model.eval()
    with torch.no_grad():
        for i, batchdata in enumerate(loader):
#            print (len(batchdata))
            img,labels,index,spatialWeights,maxDist=batchdata

            mask_generation_time_start = time.time()
            resized_img = torch.nn.functional.interpolate(img, size=(224,224), mode='bilinear', align_corners=False)
            resized_img = resized_img.to(device)
            out = region_mask_model(resized_img.expand(-1,3,-1,-1)) # TODO: change number of input channels in the model
            out = out.view(-1, 1, 448//16, 448//16) # TODO: change this to 224//16
            mask_out = (torch.sigmoid(out) > 0.5).float()
            h, w = img.shape[-2]//16, img.shape[-1]//16
            rmask = torch.nn.functional.interpolate(mask_out, size=(h,w), mode='bilinear', align_corners=False)
            rmask = rmask.repeat_interleave(16, dim=2).repeat_interleave(16, dim=3)
            sparsity = 1 - rmask.sum() / rmask.numel()
            mask_generation_time = time.time() - mask_generation_time_start

            model_time_start = time.time()
            data = img.to(device)
            data = data * rmask

            target = labels.to(device).long()  
            output = model(data)
                        
            predict = get_predictions(output)
            model_time = time.time() - model_time_start

            iou = mIoU(predict, labels)
            ious.append(iou)
            sparsities.append(sparsity.item())
            mask_generation_times.append(mask_generation_time)
            model_times.append(model_time)
    return np.average(ious), np.average(sparsities), np.average(mask_generation_times), np.average(model_times)

#%%
if __name__ == '__main__':
    
    args = parse_args()
    kwargs = vars(args)

    if args.useGPU:
        device=torch.device("cuda")
        torch.cuda.manual_seed(12)
    else:
        device=torch.device("cpu")
        torch.manual_seed(12)
        
    torch.backends.cudnn.deterministic=False
    
    if args.model not in model_dict:
        print ("Model not found !!!")
        print ("valid models are:",list(model_dict.keys()))
        exit(1)
    
    LOGDIR = 'logs/{}'.format(args.expname)
    os.makedirs(LOGDIR, exist_ok=True)
    os.makedirs(LOGDIR+'/models',exist_ok=True)
    logger = Logger(os.path.join(LOGDIR,'logs.log'))
    
    model = model_dict[args.model]
    model  = model.to(device)
    n_params = sum([p.numel() for p in model.parameters()])
    print('Model parameters:',n_params)
    
    region_mask_model = ViT(img_size=224, 
    patch_size=16, embed_dim=192, depth=3, num_heads=3, mlp_ratio=4, qkv_bias=True,
    norm_layer=partial(torch.nn.LayerNorm, eps=1e-6))     
    # pretrained_dir = '../tiny_yolo_sdnn/results_region_mask_deit_tiny_img_size_224/rm_student.pth'
    # pretrained_dir = 'results/train/region_mask_network_ImageNetVID_224_ep20/base_672//weights_epoch_17.pth'
    
    if args.rm_load is not None:
        checkpoint = torch.load(args.rm_load, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % args.load)
        # checkpoint_model = checkpoint['model']
        state_dict = region_mask_model.state_dict()
       
        # interpolate position embedding
        interpolate_pos_embed(region_mask_model, checkpoint)

        # load pre-trained model
        msg = region_mask_model.load_state_dict(checkpoint, strict=False)
        print(msg)

    region_mask_model = region_mask_model.to(device)

    if args.load is not None:
        msg = model.load_state_dict(torch.load(args.load))
        print(msg)
    # model.train()
    nparams = get_nparams(model)
        
    Path2file = args.dataset
    train = IrisDataset(filepath = Path2file,split='train',
                             transform = transform, **kwargs)
    
    valid = IrisDataset(filepath = Path2file , split='validation',
                            transform = transform, **kwargs)
    
    trainloader = DataLoader(train, batch_size = args.bs,
                             shuffle=True, num_workers = args.workers)
    
    validloader = DataLoader(valid, batch_size = args.bs,
                             shuffle= False, num_workers = args.workers)

    miou, sparsity, mask_generation_time, model_time = accuracy(validloader, model, region_mask_model)
    totalperf = total_metric(nparams, miou)
    f = 'mIoU: {} Complexity: {} total: {} sparsity: {} Mask Generation Time: {}s Model Time:{}s'
    logger.write(f.format(miou, nparams, totalperf, sparsity, mask_generation_time, model_time))



