"""Bounded FP64 prefix moments in the frozen trailing-window operation order."""

from collections import deque

import numpy as np


class TrailingObservations:
    def __init__(self, shape, windows=(5,15)):
        if not windows or tuple(sorted(set(windows)))!=windows or any(type(x) is not int or not 1<=x<=255 for x in windows):
            raise ValueError('trailing windows require sorted unique minute widths of 1 through 255')
        self.windows = windows
        self.prefix = deque([(np.zeros(shape),np.zeros(shape),np.zeros(shape,np.int64))],maxlen=max(windows)+1)

    def advance(self, values, captured, *, all_deviations=False):
        valid = np.where(captured,values,0.).astype(np.float64)
        running_sum,running_square,running_count = self.prefix[-1]
        updated = (running_sum+valid,running_square+valid*valid,running_count+captured)
        left = tuple(self.prefix[-min(len(self.prefix),width)] for width in self.windows)
        count = np.stack(tuple(updated[2]-row[2] for row in left),axis=-1)
        denom = count.clip(min=1)
        mean = np.stack(tuple(updated[0]-row[0] for row in left),axis=-1)/denom
        if all_deviations:
            mean_square = np.stack(tuple(updated[1]-row[1] for row in left),axis=-1)/denom
            difference = mean_square-mean**2
        else:
            mean_square = (updated[1]-left[-1][1])/denom[...,-1]
            difference = mean_square-mean[...,-1]**2
        deviation = np.sqrt(np.maximum(difference,0.)).astype(np.float32)
        self.prefix.append(updated)
        return mean.astype(np.float32),deviation,count.astype(np.uint8)
