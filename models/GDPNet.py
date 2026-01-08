#! /usr/bin/python3
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np
from extensions.chamfer_dist import ChamferDistanceL2,ChamferDistanceL1,Chamfer3DDistCompat

from models.pointnet import PointNet_SA_Module_KNN, MLP_Res, UpLayer, fps_subsample, Transformer, FeatureExtractor, Linear_ResBlock, SeedGenerator, MLP_CONV, self_attention

from .build import MODELS

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x

class ChannelGroupAttention(nn.Module):
    def __init__(self, dim, groups, num_heads):
        super(ChannelGroupAttention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.groups = groups

    def forward(self, x):
        B, S, C = x.shape
        assert C % self.groups == 0, "C must be divisible by groups."
        assert S % self.num_heads == 0, "S must be divisible by num_heads."

        # [B, S, C] -> [B, C, S] -> [B, groups, group_size, S] -> [B*groups, group_size, S]
        x = x.transpose(1, 2)
        group_size = C // self.groups
        x = x.view(B, self.groups, group_size, S)
        x = x.reshape(-1, group_size, S)  # [B*groups, group_size, S]

        head_dim = S // self.num_heads
        scale = head_dim ** -0.5

        # 拆多头: [B*groups, group_size, S] -> [B*groups, num_heads, group_size, head_dim]
        q = x.view(-1, group_size, self.num_heads, head_dim).permute(0, 2, 1, 3)
        k = q
        v = q

        # 注意力
        attn = (q @ k.transpose(-2, -1)) * scale   # [B*groups, num_heads, group_size, group_size]
        attn = F.softmax(attn, dim=-1)
        out = attn @ v                             # [B*groups, num_heads, group_size, head_dim]

        # 合并多头: [B*groups, group_size, S]
        out = out.transpose(1, 2).reshape(-1, group_size, S)

        # 还原: [B, S, C]
        out = out.view(B, self.groups, group_size, S).reshape(B, C, S).transpose(1, 2)
        return out

# Channel Transformer Feature Fuse
class CTFFBlock(nn.Module):
    def __init__(self, dim, num_heads, num_groups=8, drop=0.0):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.groups = num_groups

        self.CTLayer = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # global average pooling: point feature --> channel feature
            nn.Conv1d(dim, dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(dim // 2),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(dim // 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(dim),
            nn.Sigmoid(),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.groupattn = ChannelGroupAttention(dim, self.groups, num_heads)  # 仅保留组注意力
        self.dropout1 = nn.Identity(drop)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn1 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(dim, dim),
        )

        self.norm3 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.dropout2 = nn.Dropout(drop)
        self.norm4 = nn.LayerNorm(dim)
        self.ffn2 = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(dim, dim),
        )

    def forward(self, feat_p, feat_s):  
        cat_features = torch.cat([feat_p, feat_s], dim=-1)  # B, N, C 

        x = cat_features.transpose(1, 2).contiguous()  # B, C, N
        channel_weight = self.CTLayer(x).transpose(1, 2) # B, 1, C
        x = cat_features * channel_weight   # B, N, C

        x1 = x + self.dropout1(self.groupattn(self.norm1(x)))
        x1 = x1 + self.dropout1(self.ffn1(self.norm2(x1)))

        x2 = x1 + self.dropout2(self.attn(self.norm3(x1), self.norm3(x1), self.norm3(x1))[0])
        x2 = x2 + self.dropout2(self.ffn2(self.norm4(x2)))

        return x2


class local_encoder(nn.Module):
    def __init__(self,out_channel=128):
        super(local_encoder, self).__init__()
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=128 * 2, layer_dims=[256, out_channel])
        self.transformer = Transformer(out_channel, dim=64)

    def forward(self,input):
        feat = self.mlp_1(input)
        feat = torch.cat([feat,torch.max(feat, 2, keepdim=True)[0].repeat((1, 1, feat.size(2)))], 1)
        feat = self.mlp_2(feat)
        feat = self.transformer(feat,input)

        return feat

class CrossFormer(nn.Module):

    def __init__(self, dim, out_dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0, drop_path=0.1):
        super().__init__()
        self.bn1 = nn.LayerNorm(dim)
        self.bn2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = nn.Identity()
        self.bn3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(dim, out_dim),
        )

    def forward(self, x, y):
        short_cut = x
        x = self.bn1(x)
        y = self.bn2(y)
        x = self.attn(query=x, key=y, value=y)[0]
        x = short_cut + self.drop_path(x)
        x = x + self.drop_path(self.ffn(self.bn3(x)))
        return x

class Fusion(nn.Module):
    def __init__(self, in_channel=512):
        super(Fusion, self).__init__()
        
        self.corssformer_1 = CrossFormer(in_channel, in_channel, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0)
        self.corssformer_2 = CrossFormer(in_channel, in_channel, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0)
    
    def forward(self, feat_x, feat_y):
        # cross attention
        feat = self.corssformer_1(feat_x, feat_y)
        
        # self attention
        feat = self.corssformer_2(feat, feat)
        return feat
    
class decoder(nn.Module):
    def __init__(self, in_channel=512):
        super(decoder, self).__init__()
        
        self.corssformer_1 = CrossFormer(in_channel, in_channel, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0)
    
    def forward(self, feat_x, feat_y):

        feat = self.corssformer_1(feat_x, feat_y)

        return feat
    
class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, d_model):
        super(SinusoidalPositionalEmbedding, self).__init__()
        if d_model % 2 != 0:
            raise ValueError(f'Sinusoidal positional encoding with odd d_model: {d_model}')
        self.d_model = d_model
        div_indices = torch.arange(0, d_model, 2).float()
        div_term = torch.exp(div_indices * (-np.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term)

    def forward(self, emb_indices):
        r"""Sinusoidal Positional Embedding.

        Args:
            emb_indices: torch.Tensor (*)

        Returns:
            embeddings: torch.Tensor (*, D)
        """
        input_shape = emb_indices.shape
        omegas = emb_indices.view(-1, 1, 1) * self.div_term.view(1, -1, 1)  # (-1, d_model/2, 1)
        sin_embeddings = torch.sin(omegas)
        cos_embeddings = torch.cos(omegas)
        embeddings = torch.cat([sin_embeddings, cos_embeddings], dim=2)  # (-1, d_model/2, 2)
        embeddings = embeddings.view(*input_shape, self.d_model)  # (*, d_model)
        embeddings = embeddings.detach()
        return embeddings

# Dual-Path Geometry-Aware Decoder
class DPGAU(nn.Module):
    def __init__(self, upscale=2):
        super(DPGAU, self).__init__()
        self.up_factor = upscale
        self.mlp_1 = MLP_CONV(in_channel=3, layer_dims=[64, 128])
        self.mlp_2 = MLP_CONV(in_channel=256+512, layer_dims=[256, 128])
        self.transformer = Transformer(in_channel=128, dim=64)

        self.expand_dim_1 = MLP_CONV(in_channel=128, layer_dims=[128, 256])
        self.expand_dim_2 = MLP_CONV(in_channel=128, layer_dims=[128, 256])
        self.expand_dim_3 = MLP_CONV(in_channel=128, layer_dims=[128, 256])

        # self.mlp_3 = MLP_CONV(in_channel=256*2+512, layer_dims=[512, 256])

        self.sa1 = self_attention(256,256,dropout=0.0,nhead=8)
        self.sa2 = self_attention(256,256,dropout=0.0,nhead=8)

        self.fusion_1 = Fusion(in_channel=256)
        self.fusion_2 = Fusion(in_channel=256)
        self.corssformer_1 = CrossFormer(256, 256, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0)
        self.corssformer_2 = CrossFormer(256, 256, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0, proj_drop=0.0)

        #self.fusion_3 = Fusion(in_channel=512)
        self.CTFF = CTFFBlock(512, 4, num_groups=8, drop=0.0)
        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(512, 128),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(128, 3 * self.up_factor)
        )
        self.hidden=256
        self.sigma_d = 0.2
        self.cd_distance = Chamfer3DDistCompat()
        self.embedding1 = SinusoidalPositionalEmbedding(256)
        self.embedding2 = SinusoidalPositionalEmbedding(256)


    def forward(self, coarse, goble_fea, offsets_feat, partial_feat, offsets_points, partial_points):

        b, _, n = coarse.shape
        feat = self.mlp_1(coarse)   # b, 128, n
        feat_max = feat.max(dim=-1, keepdim=True)[0]
        feat= torch.cat([feat, 
                         feat_max.repeat(1, 1, feat.shape[-1]),
                         goble_fea.repeat(1, 1, feat.size(2))], dim=1)
        feat = self.mlp_2(feat)
        feat = self.transformer(feat, coarse)   # b, 128, n
        
        feat = self.expand_dim_1(feat)  # b, 256, n
        partial_feat = self.expand_dim_2(partial_feat)  # b, 256, n/2
        offsets_feat = self.expand_dim_3(offsets_feat)    # b, 256, n/2

        # feat = feat.transpose(2, 1).contiguous()    # (B, n, 256)
        partial_feat = partial_feat.transpose(2, 1).contiguous()    # (B, n/2, 256)
        offsets_feat = offsets_feat.transpose(2, 1).contiguous()    # (B, n/2, 256)

        half_cd_p = self.cd_distance(coarse.transpose(1, 2).contiguous(), partial_points.transpose(1, 2).contiguous())[   # 输入为b n 3 输出为 b n
                      0] / self.sigma_d
        embd_p = self.embedding1(half_cd_p).reshape(b, self.hidden, -1) # b, hidden=256, n

        half_cd_s = self.cd_distance(coarse.transpose(1, 2).contiguous(), offsets_points.transpose(1, 2).contiguous())[   # 输入为b n 3 输出为 b n
                      0] / self.sigma_d
        embd_s = self.embedding2(half_cd_s).reshape(b, self.hidden, -1) # b, hidden=256, n

        # partial part awareness
        feat_p = self.sa1(feat, embd_p.permute(2, 0, 1)).permute(0, 2, 1)  # b, n, 256
        feat_p_ = self.corssformer_1(feat_p, feat_p)  # b, n, 256
        # offsets part awareness
        feat_s = self.sa2(feat, embd_s.permute(2, 0, 1)).permute(0, 2, 1) # b, n, 256
        feat_s_ = self.corssformer_2(feat_s, feat_s)  # b, n, 256

        feat_p_a = self.fusion_1(feat_p_, partial_feat)
        feat_s_a = self.fusion_2(feat_s_, offsets_feat)

        # fusion feature
        F_all_ = self.CTFF(feat_p_a, feat_s_a)  # b, n, 512

        offset = self.fc(F_all_).view(b, -1, 3) # B, N * up_ratio, 3
        pcd_up = coarse.transpose(2, 1).contiguous().unsqueeze(dim=2).repeat(1, 1, self.up_factor, 1).view(b, -1, 3) + offset

        return pcd_up

# Keypoint shift Module
class KSM(nn.Module):
    def __init__(self, out_dim=512, num_point=512):
        super(KSM, self).__init__()
        self.num_point = num_point
        self.sa_module_1 = PointNet_SA_Module_KNN(512, 16, 3, [64, 128], group_all=False, if_bn=False, if_idx=True)
        self.transformer_1 = Transformer(128, dim=64, n_knn=16)
        if self.num_point == 512:
            self.sa_module_2 = PointNet_SA_Module_KNN(256, 16, 128, [256, 128], group_all=False, if_bn=False, if_idx=True)
            self.transformer_2 = Transformer(128, dim=64, n_knn=16)
        self.expanding = MLP_CONV(in_channel=128, layer_dims=[384, out_dim])     
        
        self.offset_head = nn.Sequential(
            nn.Linear(2*out_dim, 512),  # 输入keyfeatures + gf_feat
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 3)
        )

    def forward(self, point_cloud):
        b = point_cloud.shape[0]
        l0_xyz = point_cloud
        l0_points = point_cloud

        # get the key points and its features
        l1_xyz, l1_points, idx1 = self.sa_module_1(l0_xyz, l0_points)  # (B, 3, 512), (B, 128, 512)
        l1_points = self.transformer_1(l1_points, l1_xyz)
        if self.num_point == 512:
            keypoints, keyfeatures, idx2 = self.sa_module_2(l1_xyz, l1_points)  # (B, 3, 256), (B, 128, 256)
            keyfeatures = self.transformer_2(keyfeatures, keypoints)
        else:
            keypoints, keyfeatures, idx2 = l1_xyz, l1_points, idx1

        feat = self.expanding(keyfeatures)  # (B, out_dim, 256)   
        feat = feat.transpose(2, 1).contiguous()    # (B, 256, out_dim)
        gf_feat = feat.max(dim=1, keepdim=True)[0]  # (B, 1, out_dim)

        input_offset = torch.cat([
            feat,
            gf_feat.repeat(1, feat.size(1), 1)
        ], dim= -1) # (B, 256, out_dim+out_dim)

        # 通过MLP生成偏移
        offsets = self.offset_head(input_offset)  # [B, num_missing, 3]

        # offsets_points: 锚点(keypoints) + 偏移
        offsets_points = keypoints.transpose(1, 2) + offsets  # [B, num_missing, 3]
        offsets_points = offsets_points.transpose(1, 2).contiguous()  # [B, 3, num_missing]
        
        # 拼接生成coarse点云
        coarse = torch.cat([offsets_points, keypoints], dim=-1)  # [B, 3, 512]

        return coarse, offsets_points, keyfeatures, gf_feat, keypoints

# 3D completion
@MODELS.register_module()
class GDPNet(nn.Module):
    def __init__(self, config, **kwargs):
        """
        Args:
            dim_feat: int, dimension of global feature
            num_pc: int
            num_p0: int
            up_factors: list of int
        """
        super(GDPNet, self).__init__()
        self.up_factors = [int(i) for i in config.up_factors.split(',')]
        self.num_pred = config.num_pred
        self.use_L2 = config.l2_loss
        self.include_input = config.include_input
        self.num_seed = config.num_seed
        self.KSM = KSM(out_dim=512, num_point=self.num_seed)
        self.local_encoder = local_encoder(out_channel=128)
        self.DPGAU1 = DPGAU(upscale=self.up_factors[0])
        self.DPGAU2 = DPGAU(upscale=self.up_factors[1])
        self.build_loss_func()

    def build_loss_func(self):
        if self.use_L2==0:
            self.loss_func = ChamferDistanceL1()
        else:
            self.loss_func = ChamferDistanceL2()

    def get_loss(self, ret, gt):
        Pc, P1, P2 = ret

        cd0 = self.loss_func(Pc, gt)
        cd1 = self.loss_func(P1, gt)
        cd2 = self.loss_func(P2, gt)

        loss_all = (1*cd0 + 1*cd1 + 1*cd2) * 1e3 
        return loss_all, cd0, cd2, cd1
    
    def get_constrain(self, ret):
        Pc, P3, P1, P2 = ret

        loss_orth1 = torch.tensor(0.0, device=Pc.get_device())
        loss_orth2 = torch.tensor(0.0, device=Pc.get_device())

        return loss_orth1, loss_orth2


    def forward(self, partial_point_cloud):
        """
        Args:
            point_cloud: (B, N, 3)
        """ 

        coarse, offsets_points, keyfeatures , goble_fea, partial_points = self.KSM(partial_point_cloud.transpose(2,1).contiguous())
        goble_fea = goble_fea.transpose(2, 1).contiguous()  # b,512,1
        feat_offsets = self.local_encoder(offsets_points) # B,128,self.num_seed/2
        feat_partial = keyfeatures # B,128,self.num_seed/2
        fine1 = self.DPGAU1(coarse, goble_fea, feat_offsets, feat_partial, offsets_points, partial_points)
        fine2 = self.DPGAU2(fine1.transpose(2,1).contiguous(), goble_fea, feat_offsets, feat_partial, offsets_points, partial_points)
        if self.include_input: 
            fine2 = torch.cat([fine2, partial_point_cloud],dim=1).contiguous()
        
        rets = [coarse.transpose(2,1).contiguous(), fine1, fine2]

        return rets, offsets_points.transpose(2,1).contiguous()