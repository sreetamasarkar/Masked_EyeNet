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
#%%

def accuracy(loader, model):
    ious = []    
    model.eval()
    with torch.no_grad():
        for i, batchdata in enumerate(loader):
#            print (len(batchdata))
            img,labels,index,spatialWeights,maxDist=batchdata
            data = img.to(device)

            target = labels.to(device).long()  
            output = model(data)
                        
            predict = get_predictions(output)
            iou = mIoU(predict, labels)
            ious.append(iou)
    return np.average(ious)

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

    miou = accuracy(validloader, model)
    totalperf = total_metric(nparams, miou)
    f = 'mIoU: {} Complexity: {} total: {}'
    logger.write(f.format(miou, nparams, totalperf))



