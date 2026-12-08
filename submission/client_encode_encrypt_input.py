"""Stage 6: encrypt each pair as one query."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

pairs = torch.load(paths.PREPROCESSED_PATH, weights_only=True)

with submission_utils.get_lattica_client() as client:
    key = client.keys.load()
    for pair, query in enumerate(pairs):
        submission_utils.write_bytes(paths.ct_upload_path(pair), client.query.encrypt(query, key=key))
