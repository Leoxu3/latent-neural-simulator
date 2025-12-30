import numpy as np
import json

from torch.utils.data import Dataset

class LatentDataset(Dataset):
    def __init__(self, data_json):
        self.contexts = []
        self.trajs = []
        with open(data_json, 'r') as f:
            samples = json.load(f)
        for s in samples:
            context = np.concatenate((
                np.fromstring(s['context'][0], sep=',', dtype=np.float32), np.array([s['context'][1], s['context'][2]], dtype=np.float32)
            ))
            traj = np.array([np.fromstring(p, sep=',', dtype=np.float32) for p in s['traj']], dtype=np.float32)
            self.contexts.append(context)
            self.trajs.append(traj)

    def __len__(self):
        return len(self.contexts)

    def __getitem__(self, idx):
        return {
            'context': self.contexts[idx],
            'traj':    self.trajs[idx]
        }