"""Pack a Stage B case for transfer to the training container (lossless, smaller).

X (float32) is stored byte-shuffled and deflate-compressed; all values are restored bit for bit.
A SHA256 of X and of every array is stored so the receiver can verify the copy.
Usage: python scripts/pack_for_transfer.py <stage_b dir> <out dir> <case>...
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

KEEP = ("A_packed", "start_s", "label", "seizure_id", "file_idx", "raw_constant_channels", "channels", "sub_bands")


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for case in sys.argv[3:]:
        z = np.load(d / f"{case}_windows.npz")
        rev = np.load(d / "revised_3x" / f"{case}_parts.npz")["part"]
        X = z["X"]
        xs = np.frombuffer(X.tobytes(), np.uint8).reshape(-1, 4).T.copy()
        arrays = {k: z[k] for k in KEEP}
        arrays["part_revised_3x"] = rev
        meta = {"X_shape": np.array(X.shape), "X_sha256": np.array(sha(X))}
        meta.update({f"sha_{k}": np.array(sha(v)) for k, v in arrays.items()})
        np.savez_compressed(out / f"{case}_transfer.npz", X_shuffled=xs, **arrays, **meta)
        print(case, (out / f"{case}_transfer.npz").stat().st_size, flush=True)


def unpack(path):
    z = np.load(path)
    shape = tuple(int(v) for v in z["X_shape"])
    X = np.frombuffer(z["X_shuffled"].T.copy().tobytes(), np.float32).reshape(shape)
    assert sha(X) == str(z["X_sha256"]), "X checksum mismatch"
    out = {"X": X}
    for k in list(KEEP) + ["part_revised_3x"]:
        assert sha(z[k]) == str(z[f"sha_{k}"]), f"{k} checksum mismatch"
        out[k] = z[k]
    return out


if __name__ == "__main__":
    main()
