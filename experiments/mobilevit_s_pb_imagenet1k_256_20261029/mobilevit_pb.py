"""MobileViT-v1 Small with the pinned Partition & Block split after the stem."""
import torch
from torch import nn
from torch.nn import functional as F

PB_SOURCE_COMMIT = "0c0dc8cc46b1241ad0f1ecd1d2a756042ec58677"
APPLE_CVNETS_COMMIT = "9b4d544e46011407dc12cde3735422b5eb8dc265"
STAGES = ("stem", "layer_1", "layer_2", "layer_3", "layer_4", "layer_5", "expansion")
VARIANT = "small"

def conv_norm_act(i, o, k, stride=1, groups=1, activate=True):
    x = [nn.Conv2d(i, o, k, stride, padding=k // 2, groups=groups, bias=False), nn.BatchNorm2d(o)]
    if activate: x.append(nn.SiLU(inplace=True))
    return nn.Sequential(*x)

def scale_channels(base_channels, r, divisor=8):
    if r <= 0:
        raise ValueError("r must be greater than zero.")
    if not isinstance(divisor, int) or divisor < 1:
        raise ValueError("divisor must be a positive integer.")
    return max(divisor, round(base_channels * r / divisor) * divisor)

def group_norm(num_channels):
    for groups in (8, 4, 2, 1):
        if num_channels % groups == 0:
            return nn.GroupNorm(groups, num_channels)

class InvertedResidual(nn.Module):
    def __init__(self, i, o, stride, expansion):
        super().__init__(); hidden = int(round(i * expansion)); layers = []
        if expansion != 1: layers.append(conv_norm_act(i, hidden, 1))
        layers += [conv_norm_act(hidden, hidden, 3, stride, groups=hidden), conv_norm_act(hidden, o, 1, activate=False)]
        self.block = nn.Sequential(*layers); self.use_residual = stride == 1 and i == o
    def forward(self, x):
        y = self.block(x); return x + y if self.use_residual else y

class TransformerBlock(nn.Module):
    def __init__(self, dim, ffn, heads=4):
        super().__init__(); self.n1 = nn.LayerNorm(dim); self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim); self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.SiLU(), nn.Linear(ffn, dim))
    def forward(self, x):
        y = self.n1(x); x = x + self.attn(y, y, y, need_weights=False)[0]; return x + self.ffn(self.n2(x))

class MobileViTBlock(nn.Module):
    def __init__(self, channels, dim, ffn, depth):
        super().__init__(); self.local = nn.Sequential(conv_norm_act(channels, channels, 3), nn.Conv2d(channels, dim, 1, bias=False))
        self.global_rep = nn.Sequential(*(TransformerBlock(dim, ffn) for _ in range(depth)), nn.LayerNorm(dim))
        self.projection = conv_norm_act(dim, channels, 1); self.fusion = conv_norm_act(2 * channels, channels, 3)
    def forward(self, x):
        residual = x; y = self.local(x); b, _, h, w = y.shape; p = 2
        ph, pw = (h + p - 1) // p * p, (w + p - 1) // p * p
        if (ph, pw) != (h, w): y = F.interpolate(y, (ph, pw), mode="bilinear", align_corners=False)
        y = y.reshape(b, y.shape[1], ph // p, p, pw // p, p).permute(0, 3, 5, 2, 4, 1).reshape(b*p*p, (ph//p)*(pw//p), y.shape[1])
        y = self.global_rep(y).reshape(b, p, p, ph//p, pw//p, -1).permute(0, 5, 3, 1, 4, 2).reshape(b, -1, ph, pw)
        if (ph, pw) != (h, w): y = F.interpolate(y, (h, w), mode="bilinear", align_corners=False)
        return self.fusion(torch.cat((residual, self.projection(y)), 1))

class MobileViTBackbone(nn.Module):
    def __init__(self):
        super().__init__(); e=4; self.stem=conv_norm_act(3,16,3,2); self.layer_1=InvertedResidual(16,32,1,e)
        self.layer_2=nn.Sequential(InvertedResidual(32,64,2,e),InvertedResidual(64,64,1,e),InvertedResidual(64,64,1,e))
        cur=64
        for name,(c,d,f,n) in zip(("layer_3","layer_4","layer_5"),((96,144,288,2),(128,192,384,4),(160,240,480,3))):
            setattr(self,name,nn.Sequential(InvertedResidual(cur,c,2,e),MobileViTBlock(c,d,f,n))); cur=c
        self.expansion=conv_norm_act(cur,640,1)
        self.reset_parameters()
    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m,nn.Conv2d): nn.init.kaiming_normal_(m.weight,mode="fan_out")
            elif isinstance(m,(nn.BatchNorm2d,nn.LayerNorm)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m,nn.Linear): nn.init.normal_(m.weight,0,.01); nn.init.zeros_(m.bias)
            elif isinstance(m,nn.MultiheadAttention): nn.init.normal_(m.in_proj_weight,0,.01); nn.init.zeros_(m.in_proj_bias)

class ProtectedEncoder(nn.Module):
    def __init__(self, input_channels=16, output_dim=256, protected_width=1.0, pool_size=2):
        super().__init__()
        if not isinstance(pool_size, int) or pool_size < 1:
            raise ValueError("pool_size must be a positive integer.")
        c1=scale_channels(32,protected_width); c2=scale_channels(64,protected_width); c3=scale_channels(128,protected_width)
        self.feature_extractor=nn.Sequential(nn.Conv2d(input_channels,c1,3,padding=1,bias=False),group_norm(c1),nn.GELU(),nn.Conv2d(c1,c2,3,2,padding=1,bias=False),group_norm(c2),nn.GELU(),nn.Conv2d(c2,c3,3,2,padding=1,bias=False),group_norm(c3),nn.GELU(),nn.Conv2d(c3,c3,3,padding=1,bias=False),group_norm(c3),nn.GELU())
        self.pool=nn.AdaptiveAvgPool2d((pool_size,pool_size)); self.projection=nn.Sequential(nn.Flatten(),nn.Linear(c3*pool_size**2,output_dim)); self.feature_channels=(c1,c2,c3); self.pool_size=pool_size
    def forward(self,x): return self.projection(self.pool(self.feature_extractor(x)))

class PBFusion(nn.Module):
    def __init__(self, classes=1000):
        super().__init__(); self.merge=nn.Sequential(nn.Linear(512,512),nn.ReLU(inplace=True),nn.Dropout(.3),nn.Linear(512,256),nn.ReLU(inplace=True),nn.Linear(256,classes))
    def forward(self,p,o): return self.merge(torch.cat((p,o),1))

class PartitionBlockMobileViTSmall(nn.Module):
    def __init__(self,num_classes=1000,mask_side=None,protected_width=1.0,protected_pool_size=2,mask_fill="learned",protected_output_dim=256,ordinary_output_dim=256):
        super().__init__();
        if num_classes < 1: raise ValueError("num_classes must be positive")
        if mask_fill not in {"learned","zero"}: raise ValueError("mask_fill must be learned or zero")
        self.model_type="mobilevit_s_pb"; self.pb_source_commit=PB_SOURCE_COMMIT; self.split_name="stem"; self.num_classes=num_classes; self.mask_fill_type=mask_fill
        backbone=MobileViTBackbone()
        self.client=backbone.stem
        self.server_backbone=nn.ModuleList([backbone.layer_1,backbone.layer_2,backbone.layer_3,backbone.layer_4,backbone.layer_5,backbone.expansion])
        self.protected=ProtectedEncoder(16,protected_output_dim,protected_width,protected_pool_size); self.ordinary=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(640,ordinary_output_dim)); self.fusion=PBFusion(num_classes)
        if mask_side is not None and (mask_side < 1 or mask_side > 128):
            raise ValueError("mask_side must be between 1 and 128 for this split.")
        self.grid_h=self.grid_w=mask_side if mask_side is not None else 128//3; self.mask_side=mask_side; self.protected_width=protected_width; self.protected_pool_size=protected_pool_size
        if mask_fill=="learned": self.mask_fill=nn.Parameter(torch.zeros(1,16,1,1))
        else: self.register_buffer("mask_fill",torch.zeros(1,16,1,1))
    def central_partition_bounds(self,s):
        h,w=s.shape[-2:]; hs=max((h-self.grid_h+1)//2,0); he=min(hs+self.grid_h,h); ws=max((w-self.grid_w+1)//2,0); we=min(ws+self.grid_w,w); return hs,he,ws,we
    def protected_crop(self,s):
        hs,he,ws,we=self.central_partition_bounds(s); crop=s[:,:,hs:he,ws:we]
        if crop.shape[2] != self.grid_h or crop.shape[3] != self.grid_w:
            crop=F.pad(crop,(0,self.grid_w-crop.shape[3],0,self.grid_h-crop.shape[2]),mode="constant",value=0)
        return crop
    def masked_feature(self,s):
        hs,he,ws,we=self.central_partition_bounds(s); mask=torch.ones_like(s); mask[:,:,hs:he,ws:we]=0; fill=self.mask_fill.to(dtype=s.dtype,device=s.device); return s*mask+fill*(1-mask)
    def attacker_visible_features(self,x): return self.masked_feature(self.client(x))
    def forward_parts(self,x):
        s=self.client(x); p=self.protected(self.protected_crop(s)); o=self.masked_feature(s)
        for layer in self.server_backbone:o=layer(o)
        return p,self.ordinary(o)
    def forward(self,x):
        p,o=self.forward_parts(x); return self.fusion(p,o)

def parameter_count(model): return sum(p.numel() for p in model.parameters())
