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
from functools import partial
#%%
import edgaze.bbox_predictor as bbox_predictor
import edgaze.emulator as emulator
import cv2
from torchprofile import profile_macs
IMAGE_MOD = 16
BBOX_EXTRA_SPACE = 20
FULL_DENSITY = 100

def downsize(img, size):
    """downsample the image"""
    img_shape = img.shape
    dim = (img_shape[1] // size, img_shape[0] // size)
    fx = 1.0 / size
    fy = 1.0 / size
    resized_img = cv2.resize(
        src=img, dsize=dim, fx=fx, fy=fy, interpolation=cv2.INTER_AREA
    )
    return resized_img

def accuracy(loader, model, bbox_predictor, simple_emulator, device):
    ious = []   
    sparsities = [] 
    model.eval()
    with torch.no_grad():
        for i, batchdata in enumerate(loader):
#            print (len(batchdata))
            # if i == 10:
            #     break
            img,labels,index,spatialWeights,maxDist=batchdata
            img_shape = img.shape
            result_frame = np.zeros((img.shape[-2], img.shape[-1]))

            img_down = img.squeeze(0).permute(1,2,0).cpu().numpy()
            img_down = downsize(img_down, 2)
            events, event_map = simple_emulator.generate_events(img_down)
            bbox = bbox_predictor.predict(event_map)

            density = FULL_DENSITY
            if bbox is not None:
                density = simple_emulator.calc_density(
                    events, bbox, (img.shape[-2], img_shape[-1]), 2
                )
            else:
                bbox = {
                "x_min": 0,
                "x_max": img.shape[-1],
                "y_min": 0,
                "y_max": img.shape[-2],
            }
            # increase the bbox size by reducing the y_min
            y_min = max(bbox["y_min"] - BBOX_EXTRA_SPACE, 0)
            x_min = bbox["x_min"]
            y_max = min((bbox["y_max"] + 1), img_shape[-2])
            x_max = min((bbox["x_max"] + 1), img_shape[-1])

            # make the cropped image dimension to be multiple of 16
            y_max = y_max - ((y_max - y_min) % IMAGE_MOD)
            x_max = x_max - ((x_max - x_min) % IMAGE_MOD)
    
            # crop the original image based on bbox
            frame = img[:, :, y_min:y_max, x_min:x_max]
            data = torch.tensor(frame, device=device).float()
            # data = img.to(device)

            output = model(data)
            target = labels[:, y_min:y_max, x_min:x_max]    
            predict = get_predictions(output)
            iou = mIoU(predict, target)
            ious.append(iou)
            # sparsities.append(sparsity.item())

            result_frame[y_min:y_max, x_min:x_max] = predict[0]
            bbox_predictor.update(result_frame, density)
    return np.average(ious), np.average(sparsities)

#%%

def calculate_encoder_decoder_params_flops(model, input_size, device):
    p_enc, p_dec = 0, 0
    for name, param in model.named_parameters():
        if "down" in name:
            p_enc += param.numel()
        else:
            p_dec += param.numel() 

    input = torch.randn(input_size).to(device)
    macs = profile_macs(model, input)
    # calculate encoder params and flops
    enc_macs, enc_params = 0, 0
    x1 = model.down_block1(input)
    macs1 = profile_macs(model.down_block1, input)
    enc_macs += macs1
    x2 = model.down_block2(x1)
    macs2 = profile_macs(model.down_block2, x1)
    enc_macs += macs2
    x3 = model.down_block3(x2)
    macs3 = profile_macs(model.down_block3, x2)
    enc_macs += macs3
    x4 = model.down_block4(x3)
    macs4 = profile_macs(model.down_block4, x3)
    enc_macs += macs4
    x5 = model.down_block5(x4)
    macs5 = profile_macs(model.down_block5, x4)
    enc_macs += macs5
    dec_macs = macs - enc_macs
    
    params = (p_enc + p_dec) / 10 ** 6
    enc_params = p_enc / 10 ** 6
    dec_params = p_dec / 10 ** 6
    macs = macs / 10 ** 9
    enc_macs = enc_macs / 10 ** 9
    dec_macs = dec_macs / 10 ** 9

    # dec_params = params - enc_params
    print(f"Total: {macs} G, {params} M")
    print(f"Encoder: {enc_macs} G, {enc_params} M")
    print(f"Decoder: {dec_macs} G, {dec_params} M")
    return macs, params, enc_macs, enc_params, dec_macs, dec_params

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

    simple_emulator = emulator.SimpleEmulator(
            blur_size=3, 
            clip_val=10, 
            threshold_ratio=0.3
        )
    bbox_pred = bbox_predictor.BBoxPredictor(
                    device, scaledown=2, preview=False, 
                    bbox_model_path="model_weights/G030_c32_best.pth",
                    density_threshold=0.05,
                    disable_edge_info=False)
    if args.load is not None:
        msg = model.load_state_dict(torch.load(args.load))
        print(msg)
    # model.train()
    nparams = get_nparams(model)
    
    # Parameters and FLOPs
    # input_size = (1, 1, 400, 640)
    # macs, params, enc_macs, enc_params, dec_macs, dec_params = calculate_encoder_decoder_params_flops(model, input_size, device)

    Path2file = args.dataset
    train = IrisDataset(filepath = Path2file,split='train',
                             transform = transform, **kwargs)
    
    valid = IrisDataset(filepath = Path2file , split='validation',
                            transform = transform, **kwargs)
    
    trainloader = DataLoader(train, batch_size = args.bs,
                             shuffle=True, num_workers = args.workers)
    
    validloader = DataLoader(valid, batch_size = args.bs,
                             shuffle= False, num_workers = args.workers)

    miou, sparsity = accuracy(validloader, model, bbox_pred, simple_emulator, device)
    totalperf = total_metric(nparams, miou)
    f = 'mIoU: {} Complexity: {} total: {} sparsity: {}'
    logger.write(f.format(miou, nparams, totalperf, sparsity))