"""Any audio/video file -> 16 kHz mono PCM16 WAV (PyAV decode, same as stream_client).

  envs/gateway/bin/python scripts/to_wav16k.py <in> <out.wav>"""
import os
import sys

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stream_client import SR, decode  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    x = decode(sys.argv[1])
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    sf.write(sys.argv[2], x, SR, subtype="PCM_16")
    print(f"{sys.argv[2]}: {len(x) / SR:.1f} s")
