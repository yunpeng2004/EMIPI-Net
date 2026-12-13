import torch
from torch.nn import functional as F


def segmentation_loss(logits, target, boundary_weight=0., boundary_kernel=15):
    """Compute binary cross-entropy and soft Dice loss in FP32."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits, target = logits.float(), target.float()
        pixel_bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = logits.sigmoid()
        if boundary_weight:
            local = F.avg_pool2d(target, boundary_kernel, stride=1,
                                 padding=boundary_kernel//2, count_include_pad=False)
            weight = 1 + boundary_weight*(local-target).abs()
            bce = (pixel_bce*weight).sum((1, 2, 3))/weight.sum((1, 2, 3))
            overlap = (weight*p*target).sum((1, 2, 3))
            dice = (2*overlap+1)/((weight*(p+target)).sum((1, 2, 3))+1)
        else:
            bce = pixel_bce.mean((1, 2, 3))
            overlap = (p*target).sum((1, 2, 3))
            dice = (2*overlap+1)/(p.sum((1, 2, 3))+target.sum((1, 2, 3))+1)
        return (bce+1-dice).mean()
