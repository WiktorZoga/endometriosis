import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

def get_criterion(name='combined'):
    dice_loss_fn = smp.losses.DiceLoss(mode='binary')
    focal_loss_fn = smp.losses.FocalLoss(mode='binary')

    def combined_criterion(outputs, masks):
        loss = 0.5 * dice_loss_fn(outputs.cpu(), masks.cpu()) + 0.5 * focal_loss_fn(outputs.cpu(), masks.cpu())
        
        return loss.to(outputs.device)

    if name == 'dice':
        return dice_loss_fn
    elif name == 'combined':
        return combined_criterion
    else:
        raise ValueError(f"Unknown criterion: {name}")