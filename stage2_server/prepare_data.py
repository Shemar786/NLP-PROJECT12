"""Restore pinned data locally; EmoTwiCS requires the official licensed archive."""
import argparse,hashlib,json,shutil,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ES_URL='https://raw.githubusercontent.com/thu-coai/Emotional-Support-Conversation/f262d062ad74cb39b17ea476facc81568ddcba24/ESConv.json'
ES_HASH='aa0556c5b330562ba009c1cd5137486bfa2a7255f33225a6524cd58f7efdd9af'
EM_HASH='4b458b7d17e8124dc94ff677b4d2517c44bb1d4d5e063b944e6210b68825c081'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(args):
    data=ROOT/'data';data.mkdir(exist_ok=True)
    es=data/'ESConv.json'
    if not es.exists():
        temp=data/'ESConv.download';urllib.request.urlretrieve(ES_URL,temp)
        if digest(temp)!=ES_HASH:raise ValueError('ESConv checksum mismatch')
        temp.replace(es)
    if digest(es)!=ES_HASH:raise ValueError('ESConv checksum mismatch')
    print('ESConv pinned release verified')
    if args.emotwics_archive:
        source=Path(args.emotwics_archive).expanduser().resolve()
        if digest(source)!=EM_HASH:raise ValueError('Expected official EmoTwiCS v1 archive; checksum differs')
        out=data/'emotwics';out.mkdir(exist_ok=True)
        target=out/'EmoTwiCS_v1.zip'
        if source!=target.resolve():shutil.copy2(source,target)
        with zipfile.ZipFile(target) as z:
            for item in z.infolist():
                if not (out/item.filename).resolve().is_relative_to(out.resolve()):raise ValueError('Unsafe archive path')
            z.extractall(out)
        print('Official EmoTwiCS v1 archive verified and extracted')
    else:print('To restore EmoTwiCS, obtain https://lt3.ugent.be/resources/emotwics/ and pass --emotwics-archive PATH')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--emotwics-archive');main(p.parse_args())
