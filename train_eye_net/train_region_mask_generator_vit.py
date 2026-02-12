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

def lossandaccuracy(loader, model, factor):
    epoch_loss = []
    ious = []    
    model.eval()
    with torch.no_grad():
        for i, batchdata in enumerate(loader):
#            print (len(batchdata))
            img,labels,index,spatialWeights,maxDist=batchdata
            resized_img = torch.nn.functional.interpolate(img, size=(224,224), mode='bilinear', align_corners=False)
            data = resized_img.to(device)

            # generate the target mask from labels
            weight = torch.ones(1, 1, 16, 16).long()
            y = torch.nn.functional.conv2d(labels.unsqueeze(1), weight, stride=16)
            target_mask = (y > 0).float()     
            target = target_mask.to(device).long()
            # target = labels.to(device).long()  

            output = model(data.expand(-1,3,-1,-1)) # TODO: change number of input channels in the model
            output = output.view(-1, 1, 448//16, 448//16) # TODO: change this to 224//16
            output = torch.nn.functional.interpolate(output, size=target.shape[-2:], mode='bilinear', align_corners=False)
            ## loss from cross entropy is weighted sum of pixel wise loss and Canny edge loss *20
            CE_loss = criterion(output,target.float())
            loss = CE_loss * (
                torch.from_numpy(np.ones(spatialWeights.shape)).to(torch.float32).to(device) 
                + (spatialWeights).to(torch.float32).to(device)
            )
            loss = torch.mean(loss).to(torch.float32).to(device)
            epoch_loss.append(loss.item())
            predict = (torch.sigmoid(output) > 0.5).float()
            iou = mIoU(predict.cpu(), target.cpu())
            ious.append(iou)
    return np.average(epoch_loss), np.average(ious)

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
    
    # model = model_dict[args.model]
    region_mask_model = ViT(img_size=224, 
    patch_size=16, embed_dim=192, depth=2, num_heads=3, mlp_ratio=4, qkv_bias=True,
    norm_layer=partial(torch.nn.LayerNorm, eps=1e-6))     
    # pretrained_dir = '../tiny_yolo_sdnn/results_region_mask_deit_tiny_img_size_224/rm_student.pth'
    # pretrained_dir = 'results/train/region_mask_network_ImageNetVID_224_ep20/base_672//weights_epoch_17.pth'
    
    if args.load is not None:
        checkpoint = torch.load(args.load, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % args.load)
        # checkpoint_model = checkpoint['model']
        state_dict = region_mask_model.state_dict()
       
        # interpolate position embedding
        interpolate_pos_embed(region_mask_model, checkpoint)

        # load pre-trained model
        msg = region_mask_model.load_state_dict(checkpoint, strict=False)
        print(msg)

    model  = region_mask_model.to(device)
    model.train()
    nparams = get_nparams(model)
    
    optimizer = torch.optim.Adam(model.parameters(), lr = args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)

    # criterion = CrossEntropyLoss2d()
    criterion = torch.nn.BCEWithLogitsLoss()
    criterion_DICE = GeneralizedDiceLoss(softmax=True, reduction=True, useGPU=args.useGPU)
    criterion_SL = SurfaceLoss()
    
    Path2file = args.dataset
    train = IrisDataset(filepath = Path2file,split='train',
                             transform = transform, **kwargs)
    
    valid = IrisDataset(filepath = Path2file , split='validation',
                            transform = transform, **kwargs)
    
    trainloader = DataLoader(train, batch_size = args.bs,
                             shuffle=True, num_workers = args.workers)
    
    validloader = DataLoader(valid, batch_size = args.bs,
                             shuffle= False, num_workers = args.workers)


    # The weighing function for the dice loss and surface loss 
    alpha = np.zeros(((args.epochs)))
    alpha[0 : np.min([125,args.epochs])] = 1 - np.arange(1, np.min([125,args.epochs])+1) / np.min([125, args.epochs])
    if args.epochs>125:
        alpha[125:] = 1
    ious = []        
    best_miou = 0
    for epoch in range(args.epochs):
        for i, batchdata in enumerate(trainloader):
            img, labels, index, spatialWeights, maxDist= batchdata
            resized_img = torch.nn.functional.interpolate(img, size=(224,224), mode='bilinear', align_corners=False)
            data = resized_img.to(device)
            # generate the target mask from labels
            weight = torch.ones(1, 1, 16, 16).long()
            y = torch.nn.functional.conv2d(labels.unsqueeze(1), weight, stride=16)
            target_mask = (y > 0).float()     
            target = target_mask.to(device).long()
            # target = labels.to(device).long()  
            optimizer.zero_grad()            
            output = model(data.expand(-1,3,-1,-1)) # TODO: change number of input channels in the model
            output = output.view(-1, 1, 448//16, 448//16) # TODO: change this to 224//16
            output = torch.nn.functional.interpolate(output, size=target.shape[-2:], mode='bilinear', align_corners=False)
            ## loss from cross entropy is weighted sum of pixel wise loss and Canny edge loss *20
            CE_loss = criterion(output,target.float())
            loss = CE_loss * (
                torch.from_numpy(np.ones(spatialWeights.shape)).to(torch.float32).to(device) 
                + (spatialWeights).to(torch.float32).to(device)
            )
            loss = torch.mean(loss).to(torch.float32).to(device)
            # loss_dice = criterion_DICE(output,target)
            # loss_sl = torch.mean(criterion_SL(output.to(device), (maxDist).to(device)))
            
            ##total loss is the weighted sum of suface loss and dice loss plus the boundary weighted cross entropy loss
            # loss = (1 - alpha[epoch]) * loss_sl + alpha[epoch] * (loss_dice) + loss 
#            
            # predict = get_predictions(output)
            predict = (torch.sigmoid(output) > 0.5).float()
            iou = mIoU(predict.cpu(),target.cpu())
            ious.append(iou)
    
            if i%1000 == 0:
                logger.write('Epoch:{} [{}/{}], Loss: {:.3f}'.format(epoch,i,len(trainloader),loss.item()))
    
            loss.backward()
            optimizer.step()
            
        logger.write('Epoch:{}, Train mIoU: {}'.format(epoch, np.average(ious)))
        lossvalid, miou = lossandaccuracy(validloader, model, alpha[epoch])
        totalperf = total_metric(nparams, miou)
        f = 'Epoch:{}, Valid Loss: {:.3f} mIoU: {} Complexity: {} total: {}'
        logger.write(f.format(epoch, lossvalid, miou, nparams, totalperf))
        
        scheduler.step(lossvalid)
            
        ##save the model every epoch
        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), '{}/models/{}.pkl'.format(LOGDIR, args.model))


