import torch


def visible_kv_pages(queries, keys, window_left, device):
    stride = (max(keys) + 63) // 64
    pages = []
    for batch, (query, key) in enumerate(zip(queries, keys, strict=True)):
        first = max(0, key - query - window_left) // 64
        pages.extend(range(batch * stride + first, batch * stride + (key + 63) // 64))
    return torch.tensor(pages, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)


def last_blocks(queries, device):
    indices = [(batch, (query - 1) // 128) for batch, query in enumerate(queries) if query > 0]
    return torch.tensor(indices, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)


def tile_order(queries, keys, device, mode='longest'):
    tasks = []
    for batch, (query, key) in enumerate(zip(queries, keys, strict=True)):
        for block in range((query + 127) // 128):
            end = min(key, key - query + (block + 1) * 128)
            tasks.append((end, batch, block))
    if mode == 'longest':
        tasks.sort(reverse=True)
    elif mode == 'grouped':
        tasks.sort(key=lambda item: (item[0] // 2048, item[1], item[2]), reverse=True)
    elif mode != 'compact':
        raise ValueError(mode)
    indices = [(batch, block) for end, batch, block in tasks]
    return torch.tensor(indices, dtype=torch.int32, pin_memory=True).to(device, non_blocking=True)
