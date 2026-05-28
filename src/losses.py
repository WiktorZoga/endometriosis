import segmentation_models_pytorch as smp

def get_criterion(criterion_name='dice'):
    if criterion_name == 'dice':
        return smp.losses.DiceLoss(mode='binary')
    elif criterion_name == 'combined':
        dice = smp.losses.DiceLoss(mode='binary')
        focal = smp.losses.FocalLoss(mode='binary')
        def combined(outputs, masks):
            return 0.5 * dice(outputs, masks) + 0.5 * focal(outputs, masks)
        return combined
    else:
        raise ValueError(f"Nieznany typ loss: {criterion_name}")