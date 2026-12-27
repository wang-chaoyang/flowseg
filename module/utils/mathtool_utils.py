from module.data.utils import safe_onehot

def prepare_mask_cone(mask_semseg, K, cone_encoder, args, ignore_idx=255, kplus=False):
    noise_scale, rads = args.get('noise_scale',0.0), args.get('rads','0.1,1.1')
    rads = rads.split(',')
    rads = (float(rads[0]), float(rads[1]))

    if not kplus and noise_scale == 0 and hasattr(cone_encoder, 'get_dist_square'):
        valid = mask_semseg != ignore_idx
        labels = mask_semseg.masked_fill(~valid, 0)
        mask_pert = cone_encoder.encode(labels, noise_scale=noise_scale, radial_range=rads)
        mask_pert = mask_pert.masked_fill(~valid.unsqueeze(-1), 0)
    else:
        one_hot, _ = safe_onehot(mask_semseg, K, ignore_idx, kplus)
        mask_pert = cone_encoder.encode(one_hot.float(), noise_scale=noise_scale, radial_range=rads)
    return mask_pert.permute(0,3,1,2)


def prepare_mask_onehot(mask_semseg, K, ignore_idx=255, kplus=False):
    one_hot, _ = safe_onehot(mask_semseg, K, ignore_idx, kplus)
    return one_hot.permute(0, 3, 1, 2).float()