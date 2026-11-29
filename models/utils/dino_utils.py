from typing import Optional, Tuple, Union
from omegaconf import DictConfig

import torch
import torch.nn as nn

from torchtyping import TensorType


class ContrastiveHeadDINOv2(nn.Module):
    def __init__(
        self,
        in_channels: int=384,
        cnn_dim:int=128,
        hidden_dim: int=256,
        out_dim:int=128,
        dropout: float=0.1,
        ) -> None:
        super().__init__()
                
        self.in_channels = in_channels
        self.cnn_dim = cnn_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.dropout = dropout
        
        self.mid_channels = max(64, self.cnn_dim // 2)

        self.spatial_net = nn.Sequential(
            nn.BatchNorm2d(self.in_channels),
            nn.Conv2d(self.in_channels, self.mid_channels, kernel_size=1, bias=False),
            nn.GELU(),

            nn.Conv2d(self.mid_channels, self.mid_channels, kernel_size=3, padding=1, groups=self.mid_channels, bias=False),
            nn.BatchNorm2d(self.mid_channels),
            nn.GELU(),

            nn.Conv2d(self.mid_channels, self.cnn_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.cnn_dim),
            nn.GELU(),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(), 
            nn.LayerNorm(self.cnn_dim)
        )

        self.cls_norm = nn.LayerNorm(self.in_channels)

        fused_dim = self.cnn_dim + self.in_channels
        self.projector = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(fused_dim, self.hidden_dim, bias=False),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.out_dim, bias=False), 
            nn.LayerNorm(self.out_dim)
        )

    def forward(
        self, 
        patch_tokens: TensorType["batch*chunk*window", "in_channels=384", "6", "6"], 
        cls_token: TensorType["batch*chunk*window", "in_channels=384"]
        ) -> TensorType["batch*chunk*window", "out_dim"]:
        
        spatial_feat = self.spatial_net(patch_tokens) # [batch*chunk*window, cnn_dim]   
        cls_feat = self.cls_norm(cls_token) # [batch*chunk*window, in_channels]   

        fused = torch.cat([spatial_feat, cls_feat], dim=1) # [batch*chunk*window, cnn_dim+in_channels] 
        x = self.projector(fused) # [batch*chunk*window, out_dim]                       
            
        return x

class DinoV2(nn.Module):
    def __init__(
        self,
        model_name: str = "vits14",
        pretrained: bool = True,
        repo_or_dir: str = "facebookresearch/dinov2",
        source: str = "github",
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.model = torch.hub.load(
            repo_or_dir=repo_or_dir,
            model=f"dinov2_{self.model_name}",
            pretrained=pretrained,
            source=source,
        )
        self.patch_size = getattr(self.model, "patch_size", 14)

    @torch.no_grad()                  
    def forward(
        self,
        x: TensorType["batch", "chunk", "window", "channels", "height", "width"], 
        ) -> Tuple[TensorType["batch*chunk*window", "384", "6", "6"], TensorType["batch*chunk*window", "384"]]:
        
        height, width = x.shape[-2], x.shape[-1]                   
        x = self.model.forward_features(x)
            
        patch_tokens = x["x_norm_patchtokens"] # [batch*chunk*window, num_patches, feature_dim]
        patch_tokens = patch_tokens.transpose(1, 2).reshape(
            -1, 
            patch_tokens.shape[-1],
            height // self.patch_size,
            width // self.patch_size, 
            ) # [batch*chunk*window, 384, 6, 6]
        
        cls_token = x["x_norm_clstoken"] # [batch*chunk*window, 384]
                    
        return patch_tokens, cls_token
        
class DualInputIndependentHeadsModel(nn.Module):
    def __init__(
        self, 
        dino_kwargs: DictConfig, 
        head_one_kwargs: DictConfig, 
        head_two_kwargs: DictConfig
        ) -> None:
        super().__init__()
        
        self.dino_kwargs = dino_kwargs
        self.head_one_kwargs = head_one_kwargs
        self.head_two_kwargs = head_two_kwargs
        
        self.backbone = DinoV2(**self.dino_kwargs)
        self.backbone.eval() 
        for p in self.backbone.parameters(): 
            p.requires_grad_(False)
        
        self.head_one = ContrastiveHeadDINOv2(**self.head_one_kwargs) if self.head_one_kwargs is not None else None
        self.head_two = ContrastiveHeadDINOv2(**self.head_two_kwargs) if self.head_two_kwargs is not None else None
        
    def train(self, mode: bool=True):
        super().train(mode)
        self.backbone.eval() 
        
        return self
    
    def forward(
        self, 
        x: TensorType["batch", "chunk", "window", "channels", "height", "width"],
        head: str, 
        ) -> Tuple[TensorType["batch*chunk", "window", "d_model"], ...]:
    
        batch_size, chunk, window = x.shape[:3]
        x = x.reshape(batch_size*chunk*window, *x.shape[3:]) # [batch*chunk*window, channels, height, width]
    
        patch_grid, cls_token = self.backbone(x)
        
        if head == "one" and self.head_one is not None: 
            z = self.head_one(patch_grid, cls_token) # [batch*chunk*window, d_model]
        elif head == "two" and self.head_two is not None: 
            z = self.head_two(patch_grid, cls_token) # [batch*chunk*window, d_model]
        else:
            raise ValueError(f"Unsupported or uninitialized head: {head!r}")
 
        z = z.reshape(batch_size*chunk, window, -1)  # [batch*chunk, window, d_model]
        cls_token = cls_token.reshape(batch_size*chunk, window, -1) # [batch*chunk, window, d_model]
        
        return z, cls_token