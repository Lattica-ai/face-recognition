"""Stage 8: decrypt each pair's similarity score and write the scores as the harness's predictions, one line per
pair in the pairs' order."""
import sys

import submission_utils

paths = submission_utils.init(sys.argv)

with submission_utils.get_lattica_client() as client:
    key = client.keys.load()
    scores = [client.query.decrypt(paths.ct_download_path(pair).read_bytes(), key=key).item()
              for pair in range(paths.NUM_PAIRS)]

paths.PREDICTIONS_PATH.write_text("".join(f"{score:.6f}\n" for score in scores))
