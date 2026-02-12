from functools import partial
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

import numpy as np
from torch.utils.data import DataLoader
import torch.nn.functional as F

from timm.models.vision_transformer import PatchEmbed, Block, DropPath
import math
# from .helpers import complement_idx
from timm.layers import DropPath, to_2tuple, trunc_normal_
from os.path import join as pjoin
from scipy import ndimage
import os 


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class MainAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., keep_rate=1.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # self.keep_rate = keep_rate
        # assert 0 < keep_rate <= 1, "keep_rate must > 0 and <= 1, got {0}".format(keep_rate)

    def forward(self, x, keep_rate=0.7, return_idx=False):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_score = attn[:, :, 0, 1:].mean(dim=1)  # [B, N-1]
        attn_fmap = attn
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        # Compute top tokens by class attention
        idx = None
        if (keep_rate < 1.) and return_idx:
            left_tokens = math.ceil(keep_rate * (N - 1))
            cls_attn = attn[:, :, 0, 1:]  # [B, H, N-1] 
            cls_attn = cls_attn.mean(dim=1)  # [B, N-1] # token importance score: score corresponding to cls token
            _, idx = torch.topk(cls_attn, left_tokens, dim=1, largest=True, sorted=True)  # [B, left_tokens]
            index = idx.unsqueeze(-1).expand(-1, -1, C)  # [B, left_tokens, C]
            return x, idx, index, attn_score, attn_fmap
        return x, None, None, None, None
    
class MainBlock(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, fuse_token=False, main_branch_ratio=1.0):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = MainAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.fuse_token = fuse_token
        # self.main_branch_ratio = main_branch_ratio

    
    def forward(self, x, keep_rate=0.7, return_idx=False):
        tmp, idx, index, cls_attn, attn_fmap = self.attn(self.norm1(x), keep_rate=keep_rate, return_idx=return_idx)
        x = x + self.drop_path(tmp)

        if index is not None:
            B, N, C = x.shape
            non_cls = x[:, 1:]
            x_others = torch.gather(non_cls, dim=1, index=index)  # [B, main_tokens, C]
            x = torch.cat([x[:, 0:1], x_others], dim=1)
    
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        n_tokens = x.shape[1] - 1
        if return_idx and index is not None:
            return x, n_tokens, idx, cls_attn, attn_fmap
        return x, n_tokens, None, None, None
 
   

class ViT(nn.Module):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., hybrid_backbone=None, norm_layer=nn.LayerNorm, reprogram_index=None,
                 reprogram_network_params=None, base_keep_rate=None, drop_loc=None, global_pool=False, fuse_token=True, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models

        self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        # base_keep_rate = reprogram_network_params['keep_rate'] if reprogram_network_params is not None else 1.
       
        self.fuse_token = fuse_token
    
        self.blocks = nn.ModuleList([
            MainBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, 
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, fuse_token=fuse_token)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
      
        # Classifier head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.mask_norm = norm_layer(self.patch_embed.num_patches)
        self.mask_head = nn.Linear(self.patch_embed.num_patches, self.patch_embed.num_patches*4)
        # self.mask_head_static = nn.Linear(self.patch_embed.num_patches, self.patch_embed.num_patches)
        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)
     # Main Network

        self.drop_loc = drop_loc
        self.keep_rate = [1.0] * depth
        self.keep_rate[-1] = 0.5
        # self.main_branch_ratio = [1] * 12
        # if self.drop_loc is not None:
        #     for loc in self.drop_loc:
        #         if loc < depth - 1:
        #             self.keep_rate[loc] = base_keep_rate
        # self.keep_rate = [1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 0.5, 1.0, 1.0]
        print('Layerwise keep rate:{}'.format(self.keep_rate))

    

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    
    def forward(self, x, keep_rate=None):
        B, c, h, w = x.shape
        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        if keep_rate is None:
            keep_rate = self.keep_rate

        x = self.patch_embed(x)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for i, blk in enumerate(self.blocks):
            x, n_tokens, idx, cls_attn, attn_fmap = blk(x, return_idx=True, keep_rate=keep_rate[i])

        y = self.mask_norm(cls_attn)
        y = self.mask_head(y)

        return y


# --------------------------------------------------------
# Interpolate position embeddings for high-resolution
# References:
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------
def interpolate_pos_embed(model, checkpoint_model, key='pos_embed'):
    if key in checkpoint_model:
        pos_embed_checkpoint = checkpoint_model[key]
        embedding_size = pos_embed_checkpoint.shape[-1]
        num_patches = model.patch_embed.num_patches
        num_extra_tokens = model.pos_embed.shape[-2] - num_patches
        # height (== width) for the checkpoint position embedding
        orig_size = int((pos_embed_checkpoint.shape[-2] - num_extra_tokens) ** 0.5)
        # height (== width) for the new position embedding
        new_size = int(num_patches ** 0.5)
        # class_token and dist_token are kept unchanged
        if orig_size != new_size:
            print("Position interpolate from %dx%d to %dx%d" % (orig_size, orig_size, new_size, new_size))
            extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
            # only the position tokens are interpolated
            pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens, size=(new_size, new_size), mode='bicubic', align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            checkpoint_model[key] = new_pos_embed