"""Smoke test against a RUNNING container over HTTP (standard library only).

  python tests/smoke_test.py http://localhost:8000      # from your machine
  docker compose --profile test run --rm smoke-test     # from the compose network
"""

import json
import sys
import time
import urllib.error
import urllib.request

from samples import SAMPLES


def call(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def main(base):
    for _ in range(30):  # wait up to ~30 s for the server
        try:
            status, health = call(f"{base}/health")
            if status == 200:
                break
        except OSError:
            pass
        time.sleep(1)
    else:
        sys.exit(f"FAIL: {base}/health never answered")
    print(f"health: {health}")

    status, body = call(f"{base}/predict", {"instances": list(SAMPLES.values())})
    got = [p["cultivar"] for p in body["predictions"]]
    print(f"predict: {got} (model {body['model_version']})")
    assert status == 200 and got == list(SAMPLES), f"wrong predictions: {got}"

    bad = dict(SAMPLES["cultivar_1"], alcohol=-1)
    status, body = call(f"{base}/predict", {"instances": [bad]})
    print(f"invalid input -> HTTP {status}: {body['detail'][0]['msg']}")
    assert status == 422

    status, info = call(f"{base}/model-info")
    print(f"model-info: version {info['model_version']}, test accuracy {info['test_accuracy']}, "
          f"trained {info['trained_at']}")
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
