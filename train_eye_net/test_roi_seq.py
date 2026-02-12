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
import PIL
import torchvision

IMAGE_MOD = 16
BBOX_EXTRA_SPACE = 20
FULL_DENSITY = 100
COLOR_MAX = 255
COLOR_CAP = 256
CLIP_LIMIT = 1.5
TILE_GRID_SIZE = 8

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

def get_img(img):
    """read and finish the pre-processing on image"""
    transform = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize([0.5], [0.5]),
            ]
        )

    clahe = cv2.createCLAHE(
            clipLimit=CLIP_LIMIT, tileGridSize=(TILE_GRID_SIZE, TILE_GRID_SIZE)
        )
    H, W = img.shape[0], img.shape[1]

    # Fixed gamma value for pprocessng raw image
    table = float(COLOR_MAX) * (np.linspace(0, 1, COLOR_CAP) ** 0.8)
    img = cv2.LUT(np.array(img), table)

    img = clahe.apply(np.array(np.uint8(img)))
    img = PIL.Image.fromarray(img)

    # normalize pixel value to [-1, 1]
    img = transform(img)

    return np.array(img)


def accuracy(image_files, label_files, model, bbox_predictor, simple_emulator, device):
    ious = []   
    sparsities = [] 
    model.eval()
    with torch.no_grad():
        # for i, batchdata in enumerate(loader):
            # print (len(batchdata))
            # img,labels,index,spatialWeights,maxDist=batchdata
        for i, (framename, labelname) in tqdm(enumerate(zip(image_files, label_files))):
            labels = np.load(labelname)
            img = cv2.imread(framename, cv2.IMREAD_GRAYSCALE)
            img_no_resize = np.array(img).astype(np.uint8)
            img = img.astype(np.float32)
            img_shape = img.shape
            result_frame = np.zeros((img.shape[-2], img.shape[-1]))

            # img_down = img.squeeze(0).permute(1,2,0).cpu().numpy()
            img_down = downsize(img, 2)
            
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
            # img = skimage.color.rgb2gray(img).squeeze().astype(np.uint8)
            img = get_img(img_no_resize)
            if img.ndim == 2:
                img = np.expand_dims(img, axis=0)
            frame = img[:, y_min:y_max, x_min:x_max]
            data = torch.tensor(frame, device=device).float().unsqueeze(0)
            # data = img.to(device)

            output = model(data)
            target = labels[y_min:y_max, x_min:x_max]    
            predict = get_predictions(output)
            iou = mIoU(predict, target)
            ious.append(iou)
            # sparsities.append(sparsity.item())

            result_frame[y_min:y_max, x_min:x_max] = predict[0]
            bbox_predictor.update(result_frame, density)
    return np.average(ious), np.average(sparsities)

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
        
    Path2file = args.dataset
    train = IrisDataset(filepath = Path2file,split='train',
                             transform = transform, **kwargs)
    
    valid = IrisDataset(filepath = Path2file , split='validation',
                            transform = transform, **kwargs)
    
    trainloader = DataLoader(train, batch_size = args.bs,
                             shuffle=True, num_workers = args.workers)
    
    validloader = DataLoader(valid, batch_size = args.bs,
                             shuffle= False, num_workers = args.workers)

    label_file = open(os.path.join(Path2file,'labels.txt'),'r')
    labels = [l.split('\n')[0] for l in label_file.readlines()]
    label_file.close()
    sequences = [i.split('/')[0] for i in labels]
    sequences = list(set(sequences))
    tmiou, tsparsity = [], []
    for seq in sequences:
        if not os.path.exists(os.path.join(Path2file, seq)):
            continue
        labels_seq = [os.path.join(Path2file, i) for i in labels if i.split('/')[0]==seq]
        image_seq = [os.path.join(Path2file, seq, i.split('_')[-1].split('.npy')[0] + '.png') for i in labels_seq]
        miou, sparsity = accuracy(image_seq, labels_seq, model, bbox_pred, simple_emulator, device)
        bbox_pred.prev_bbox = None # reset for next sequence
        print('Sequence: {} mIoU: {} sparsity: {}'.format(seq, miou, sparsity))
        tmiou.append(miou)
        tsparsity.append(sparsity)
    miou = np.average(tmiou)
    sparsity = np.average(tsparsity)
    totalperf = total_metric(nparams, miou)
    f = 'mIoU: {} Complexity: {} total: {} sparsity: {}'
    logger.write(f.format(miou, nparams, totalperf, sparsity))



