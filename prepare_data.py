import lmdb
import pickle
import numpy as np

from tqdm import tqdm
from env import reference
from scipy import ndimage


N = 360
BLOCK = 8
SDF_CLIP = 0.15
DELTA = 2.0 * np.pi / N
COUNT = 1000


def _sdf45(occ):
    sdf = np.minimum(ndimage.distance_transform_edt(~occ) * DELTA, SDF_CLIP)
    blocks = sdf.reshape(45, BLOCK, 45, BLOCK).mean(axis=(1, 3))

    return (blocks / SDF_CLIP).astype(np.float32)


def _config(cell):
    index = np.asarray(cell, dtype=np.float32)

    return (-np.pi + (index + 0.5) * DELTA).astype(np.float32)


def _main():
    db = lmdb.open('./dataset/astar.lmdb', readonly=True)
    angles = np.zeros((COUNT, 32, 2), dtype=np.float32)
    starts = np.zeros((COUNT, 2), dtype=np.float32)
    goals = np.zeros((COUNT, 2), dtype=np.float32)
    maps = np.zeros((COUNT, 45, 45), dtype=np.float32)
    cells = np.zeros((COUNT, 2, 2), dtype=np.int16)

    with db.begin() as txn:
        for key in tqdm(range(COUNT)):
            start, goal, occ, path, raw, actions = pickle.loads(
                txn.get(f'{key:05d}'.encode())
            )
            angles[key] = reference.resample(raw, 32)
            starts[key] = _config(start)
            goals[key] = _config(goal)
            maps[key] = _sdf45(occ)
            cells[key, 0] = start
            cells[key, 1] = goal

    db.close()
    np.savez(
        './cache/diff_data.npz',
        angles=angles,
        start=starts,
        goal=goals,
        sdf45=maps,
        cells=cells,
    )


if __name__ == '__main__':
    _main()
