from pathlib import Path
import gzip, hashlib, struct
import numpy as np
import pandas as pd
import argparse
import base64
import json
from urllib.request import Request, urlopen
P = Path(__file__).resolve().parent / 'results'
P.mkdir(exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rda', type=Path)
    args = parser.parse_args()
    if args.rda is not None:
        b = args.rda.read_bytes()
    else:
        url = 'https://api.github.com/repos/raredd/kmdata/git/blobs/a64d33fb06b1bee1ec0354a81a314b3ae5f4a7e3'
        request = Request(url, headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'survival-causal-bounds'})
        with urlopen(request, timeout=60) as response:
            blob = json.load(response)
        b = base64.b64decode(blob['content'])
    assert hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\x00' + b).hexdigest() == 'a64d33fb06b1bee1ec0354a81a314b3ae5f4a7e3'
    a = gzip.decompress(b)
    assert a.startswith(b'RDX2\nX\n')
    i = a.index(b'Checkmate057_1A') + len(b'Checkmate057_1A')
    assert struct.unpack_from('>2i', a, i) == (787, 3)
    i += 8
    cols = []
    for typ, dtype in [(14, '>f8'), (13, '>i4'), (781, '>i4')]:
        assert struct.unpack_from('>2i', a, i) == (typ, 582)
        i += 8
        ar = np.frombuffer(a, dtype=dtype, count=582, offset=i).astype(np.dtype(dtype).newbyteorder('='))
        i += ar.nbytes
        cols.append(ar)
    assert b'\x00\x00\x00\x02d1\x00\x04\x00\t\x00\x00\x00\tnivolumab' in a[i:]
    assert set(cols[1]) == {0, 1} and set(cols[2]) == {1, 2}
    df = pd.DataFrame({'time': cols[0], 'event': cols[1], 'arm': np.where(cols[2] == 1, 'docetaxel', 'nivolumab')})
    assert df.arm.value_counts().to_dict() == {'nivolumab': 292, 'docetaxel': 290}
    df.to_csv(P / 'checkmate057_reconstructed.csv', index=False)
    print(df.groupby('arm').agg(n=('event', 'size'), events=('event', 'sum'), min_time=('time', 'min'), max_time=('time', 'max')))


if __name__ == '__main__':
    main()
