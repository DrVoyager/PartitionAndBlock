"""Architecture B with an optional normalization step inside trusted fusion."""
from torch import nn

from mobilevit_pb import PBFusion, PartitionBlockMobileViTSmall

FUSION_MODES = ('layernorm', 'original')
PARAMETERS = {'original': 6_292_824, 'layernorm': 6_293_848}


class BranchNormalizedFusion(PBFusion):
    def __init__(self, original):
        # Adopt the original classifier tensors and initialization unchanged.
        nn.Module.__init__(self)
        self.merge = original.merge
        self.protected_norm = nn.LayerNorm(256)
        self.ordinary_norm = nn.LayerNorm(256)

    def forward(self, protected, ordinary):
        return super().forward(self.protected_norm(protected), self.ordinary_norm(ordinary))


def make_architecture_b(fusion='layernorm'):
    if fusion not in FUSION_MODES:
        raise ValueError(f'Unknown Architecture B fusion {fusion}')
    model = PartitionBlockMobileViTSmall(mask_side=42, protected_width=1.0, protected_pool_size=3)
    # Match the screened Architecture B protected projection bias.
    nn.init.zeros_(model.protected.projection[1].bias)
    if fusion == 'layernorm':
        model.fusion = BranchNormalizedFusion(model.fusion)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS[fusion]:
        raise ValueError('Unexpected Architecture B parameter count')
    return model
