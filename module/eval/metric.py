import torch
from torch import Tensor


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.sum += val
        self.count += n
        self.avg = self.sum / self.count

def intersectionAndUnion(output, target, K, ignore_index=255):
    assert (output.dim() in [1, 2, 3])
    assert output.shape == target.shape
    output = output.view(-1)
    target = target.view(-1)
    max_label = torch.max(target).item()
    if max_label >= K and max_label != ignore_index:
        raise ValueError(
            f'Target label {max_label} is neither a valid class nor ignore_index={ignore_index}'
        )
    output[target == ignore_index] = ignore_index
    intersection = output[output == target]
    area_intersection = torch.histc(intersection.float(), bins=K, min=0, max=K-1)
    area_output = torch.histc(output.float(), bins=K, min=0, max=K-1)
    area_target = torch.histc(target.float(), bins=K, min=0, max=K-1)
    area_union = area_output + area_target - area_intersection
    return area_intersection, area_union, area_target

    
def printer_miou(accelerator,intersection_meter,union_meter,map_tbl):
    accelerator.print('counter:',intersection_meter.count)
    iou_class = intersection_meter.sum / (union_meter.sum + 1e-10)
    for i,name in enumerate(map_tbl):
        accelerator.print('class {}, {} iou:{:.2f}'.format(i,name,iou_class[i]*100))
    miou = torch.mean(iou_class)*100
    accelerator.print('miou:{:.2f}'.format(miou))
    return miou

