"""Restore model inputs from the two archived numeric datasets."""
import io,json,zipfile
from core13 import ROOT,sha
base=ROOT/'input'
meta=json.loads((base/'cmapss_meta.json').read_text())
archive=base/'cmapss_tables.zip'
assert sha(archive.read_bytes())==meta['archive_sha256']
dest=base/'cmapss';dest.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as data:
    assert set(data.namelist())==set(meta['members']) and data.testzip() is None
    for name,digest in meta['members'].items():
        block=data.read(name);assert sha(block)==digest
        (dest/name).write_bytes(block)
cache=base/'kitti_cache.zip'
assert sha(cache.read_bytes())==json.loads((base/'kitti_cache_meta.json').read_text())['sha']
with zipfile.ZipFile(cache) as pack:
    names={'images.csv','detections.csv','annotations.csv','detector_manifest.json'}
    assert set(pack.namelist())==names and pack.testzip() is None
    target=base/'kitti';target.mkdir(exist_ok=True)
    for name in names:(target/name).write_bytes(pack.read(name))
