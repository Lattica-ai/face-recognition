"""Stage 9: write the decrypted scores as the harness's predictions, one line per pair in the pairs' order."""
import sys

import torch

import submission_utils

paths = submission_utils.init(sys.argv)

scores = torch.load(paths.SCORES_PATH, weights_only=True)
paths.PREDICTIONS_PATH.write_text("".join(f"{score:.6f}\n" for score in scores.tolist()))
