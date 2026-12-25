"""Persistence and train-only historical-average baseline forecasts."""

import numpy as np


def persistence(flow, mask, protocol, training_mean):
    origins = protocol.origins('test')
    history = origins[:, None] - np.arange(12, 0, -1)
    observed = mask[history]
    last_index = 11 - observed[:, ::-1].argmax(axis=1)
    last_value = np.take_along_axis(flow[history], last_index[:, None], axis=1)[:, 0]
    last = np.where(observed.any(axis=1), last_value, training_mean)
    return np.repeat(last[:, None, :], 12, axis=1)


def historical_average(flow, mask, protocol):
    minutes = protocol.clock(np.arange(protocol.slots)) // 60
    stop = protocol.train_end
    train_mask = mask[:stop]
    total = np.zeros((1440, protocol.nodes), dtype=np.float64)
    count = np.zeros_like(total, dtype=np.int32)
    np.add.at(total, minutes[:stop], np.where(train_mask, flow[:stop], 0))
    np.add.at(count, minutes[:stop], train_mask)
    n = count.sum(axis=0)
    sums = total.sum(axis=0)
    if n.sum() == 0:
        raise ValueError('Historical average requires observed training targets')
    network_mean = sums.sum() / n.sum()
    station_mean = np.divide(sums, n, out=np.full(protocol.nodes, network_mean), where=n > 0)
    fallback = np.broadcast_to(station_mean, total.shape).copy()
    profile = np.divide(total, count, out=fallback, where=count > 0)
    return profile[minutes[protocol.origins('test')[:, None] + np.arange(12)]]
