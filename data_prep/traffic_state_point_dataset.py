"""Station-level 12-input, 12-target windows with calendar features."""

from datetime import timedelta

import numpy as np

from .traffic_state_datatset import normalize


class Windows:
    def __init__(self, protocol, split, flow, mask, scaler):
        self.protocol = protocol
        self.origins = protocol.origins(split)
        self.flow, self.mask = flow, mask
        self.mean, self.std = float(scaler['train_mean']), float(scaler['train_std'])
        if self.std <= 0:
            raise ValueError('Expected a positive training standard deviation')

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        former, later = slice(origin - 12, origin), slice(origin, origin + 12)
        x = np.zeros((12, self.protocol.nodes, 9), dtype=np.float32)
        x[..., 0] = normalize(self.flow[former], self.mask[former], self.mean, self.std)
        for step in range(12):
            stamp = self.protocol.start + timedelta(seconds=(origin - 12 + step) * self.protocol.seconds)
            x[step, :, 1] = (stamp.hour * 60 + stamp.minute) / 1440.
            x[step, :, 2 + stamp.weekday()] = 1.
        y = normalize(self.flow[later], self.mask[later], self.mean, self.std)[..., None]
        return {'X': x, 'y': y, 'y_mask': self.mask[later, :, None].copy()}
