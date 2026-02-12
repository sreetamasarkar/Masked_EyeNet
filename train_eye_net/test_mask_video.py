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
#%%

def topkmask(feature, keep_rate=0.3):
    # import pdb; pdb.set_trace()
    B, C, H, W = feature.shape
    feature_flat = feature.view(B, -1)
    value, _ = torch.topk(feature_flat, int(keep_rate * feature_flat.shape[1]), dim=1)
    min_value = value[:,-1].unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W) # min value to keep for each feature map
    return (feature > min_value) + 0

def accuracy(loader, model, region_mask_model, threshold=0.5, row_threshold=0.1):
    ious = []   
    sparsities = [] 
    row_sparsities = []
    model.eval()
    with torch.no_grad():
        for i, batchdata in enumerate(loader):
#            print (len(batchdata))
            img,labels,index,spatialWeights,maxDist=batchdata

            # if i % period == 0: # periodically update the region mask
            frame1 = img[0].unsqueeze(0) # only use the first frame in the batch, batch size is same as period in this case
            resized_img = torch.nn.functional.interpolate(frame1, size=(224,224), mode='bilinear', align_corners=False)
            resized_img = resized_img.to(device)
            out = region_mask_model(resized_img.expand(-1,3,-1,-1)) # TODO: change number of input channels in the model
            out = out.view(-1, 1, 448//16, 448//16) # TODO: change this to 224//16
            h, w = img.shape[-2]//16, img.shape[-1]//16
            mask_out = torch.nn.functional.interpolate(out, size=(h,w), mode='bilinear', align_corners=False)
            mask_out = (torch.sigmoid(mask_out) > threshold).float()
            # mask_out = topkmask(mask_out, keep_rate=0.3)

           # ---------------------- Row mask ----------------------
            # row_sum = mask_out.sum(dim=-1) / mask_out.shape[-1] # row-wise sum
            # row_mask = (row_sum > row_threshold).float()
            # row_mask = row_mask.unsqueeze(-1).expand(-1, -1, -1, mask_out.shape[-1])
            # mask_out = row_mask
            # -------------------------------------------------------

            rmask = mask_out.repeat_interleave(16, dim=2).repeat_interleave(16, dim=3)
            sparsity = 1 - rmask.sum() / rmask.numel()

            row_sum = rmask.sum(dim=-1)
            row_sparsity = torch.sum(row_sum == 0) / row_sum.shape[-1]

            data = img.to(device)
            data = data * rmask.expand(data.shape[0], -1, -1, -1)
            # data = data * rmask
            
            target = labels.to(device).long()  
            output = model(data)
                        
            predict = get_predictions(output)
            iou = mIoU(predict, labels)
            ious.append(iou)
            sparsities.append(sparsity.item())
            row_sparsities.append(row_sparsity.item())
    return np.average(ious), np.average(sparsities), np.average(row_sparsities)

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
    
    args.threshold = 0.05
    args.row_threshold = 0.1
    # write arguments to log file
    for arg, value in kwargs.items():
        logger.write('{}: {}'.format(arg, value))

    model = model_dict[args.model]
    model  = model.to(device)
    
    region_mask_model = ViT(img_size=224, 
    patch_size=16, embed_dim=192, depth=2, num_heads=3, mlp_ratio=4, qkv_bias=True,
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

    video_seq = [file for file in os.listdir('/data1/openEDS') if file.startswith('S_')]
    video_ids = [int(f.split('_')[-1]) for f in video_seq]
    video_ids.sort()
    video_files = ['S_'+str(i) for i in video_ids]
    
    video_miou, overall_sparsity, overall_row_sparsity = [], [], []
    for i, file in enumerate(video_files):        
        data = IrisDataset(filepath = Path2file,split=video_files[i], image_folder=None,
                                label_folder=None, transform = transform, **kwargs)        
        loader = DataLoader(data, batch_size = args.bs,
                                shuffle= False, num_workers = args.workers)

        miou, sparsity, row_sparsity = accuracy(loader, model, region_mask_model, threshold=args.threshold, row_threshold=args.row_threshold)
        f = 'Video:{} mIoU: {} Complexity: {} sparsity: {} row sparsity: {}'
        logger.write(f.format(video_files[i], miou, nparams, sparsity, row_sparsity))
        video_miou.append(miou)
        overall_sparsity.append(sparsity)
        overall_row_sparsity.append(row_sparsity)

    total_miou = np.average(video_miou)
    total_sparsity = np.average(overall_sparsity)
    total_row_sparsity = np.average(overall_row_sparsity)
    totalperf = total_metric(nparams, total_miou)
    f = 'mIoU: {} Complexity: {} total: {} sparsity: {} row sparsity: {}'
    logger.write(f.format(total_miou, nparams, totalperf, total_sparsity, total_row_sparsity))



