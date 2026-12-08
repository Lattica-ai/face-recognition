"""Stage 8: decrypt each pair's similarity score, in the pairs' order."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client() as client:
    key = client.keys.load()
    scores = [client.query.decrypt(paths.ct_download_path(pair).read_bytes(), key=key).item()
              for pair in range(paths.NUM_PAIRS)]

paths.SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
torch.save(torch.tensor(scores, dtype=torch.float64), paths.SCORES_PATH)
