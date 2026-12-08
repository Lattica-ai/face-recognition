"""Stage 5: detect and align each pair's two faces and lay them out as the model's input."""
import sys

import h5py
import torch

import face_preprocessing
import submission_utils

paths = submission_utils.init(sys.argv)

detector = face_preprocessing.load_detector()
queries = []
with h5py.File(paths.TEST_PAIRS_PATH, "r") as pairs:
    for pair in range(paths.NUM_PAIRS):
        faces = [face_preprocessing.align_face(detector, face_preprocessing.decode_image(pairs[name][pair]))
                 for name in ("image0", "image1")]
        queries.append(face_preprocessing.pair_slots(*faces))

paths.PREPROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save(torch.stack(queries), paths.PREPROCESSED_PATH)
