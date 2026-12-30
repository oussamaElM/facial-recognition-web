"""Opt-in bounded download of a fixed public fictional-gallery crop subset."""
from __future__ import annotations
import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.engine import FaceEngine, MODEL_HASHES
from backend.gallery import (
    ASSET_LIMIT, COLUMNS, DATASET, GALLERY_DIR, QUERIES, REFERENCES, REVISION,
    ROW_GROUP, ROW_GROUP_ROWS, SHARD, SHARD_SIZE, SOURCE, GalleryIndex,
    asset_image, check_asset, source_metadata,
)
DOWNLOAD_URL=f"{SOURCE}/resolve/{REVISION}/{SHARD}?download=true"
MAX_RANGE_BYTES=8*1024*1024
MAX_TOTAL_BYTES=16*1024*1024
MAX_REQUESTS=24

class BoundedRangeReader(io.RawIOBase):
    """Arrow-compatible fixed URL byte ranges, with no full-file fallback."""
    def __init__(self):
        self.position=0
        self.transferred=0
        self.requests=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=io.SEEK_SET):
        if whence not in (io.SEEK_SET,io.SEEK_CUR,io.SEEK_END):
            raise OSError("Invalid seek origin.")
        origin=(0,self.position,SHARD_SIZE)[whence]
        target=origin+offset
        if not 0<=target<=SHARD_SIZE:
            raise OSError("Seek outside the pinned shard.")
        self.position=target
        return self.position
    def read(self,size=-1):
        if size<0:size=SHARD_SIZE-self.position
        size=min(size,SHARD_SIZE-self.position)
        if size==0:return b""
        if size>MAX_RANGE_BYTES or self.transferred+size>MAX_TOTAL_BYTES or self.requests>=MAX_REQUESTS:
            raise OSError("Synthetic gallery download budget exceeded. Full-file download is not allowed.")
        start=self.position;end=start+size-1
        req=urllib.request.Request(DOWNLOAD_URL,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity",
                                                       "User-Agent":"FacePair-local-fictional-gallery/1"})
        self.requests+=1
        # Reserve requested bytes even if the request fails.
        self.transferred+=size
        with urllib.request.urlopen(req,timeout=30) as response:
            parsed=urlparse(response.url)
            host=parsed.hostname or ""
            if parsed.scheme!="https" or not (host=="huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")):
                raise OSError("Unexpected dataset range response host.")
            expected=f"bytes {start}-{end}/{SHARD_SIZE}"
            if response.status!=206 or response.headers.get("Content-Range")!=expected or response.headers.get("Content-Encoding","identity")!="identity":
                raise OSError("Server did not honor the exact pinned byte range.")
            length=response.headers.get("Content-Length")
            if length is not None and length!=str(size):
                raise OSError("Unexpected range response size.")
            data=response.read(size+1)
        if len(data)!=size:raise OSError("Incomplete or oversized range response.")
        self.position+=size
        return data

def extract_crops():
    import pyarrow.parquet as pq  # Optional download-only dependency.
    reader=BoundedRangeReader()
    parquet=pq.ParquetFile(reader,pre_buffer=False)
    if parquet.metadata.num_row_groups<=ROW_GROUP or parquet.metadata.row_group(ROW_GROUP).num_rows!=ROW_GROUP_ROWS or any(col not in parquet.schema_arrow.names for col in COLUMNS):
        raise ValueError("Unexpected pinned dataset schema or row group.")
    table=parquet.read_row_group(ROW_GROUP,columns=COLUMNS,use_threads=False)
    rows=table.to_pylist()
    if len(rows)!=ROW_GROUP_ROWS:
        raise ValueError("Unexpected selected row count.")
    chosen={}
    for spec in (*REFERENCES,*QUERIES):
        row=rows[spec.row]
        if row["identity"]!=spec.identity or row["var"]!=spec.variant or row["is_base"]!=(spec.variant=="base") or row["split"]!="train" or row["label_source"]!="machine":
            raise ValueError(f"Pinned fictional metadata mismatch: {spec.token}")
        blob=row["crop"]["bytes"]
        if not isinstance(blob,bytes):raise ValueError("Missing fictional crop bytes.")
        chosen[spec.token]=check_asset(blob,spec)
    return chosen,reader.transferred,reader.requests

def install(engine,chosen):
    if GALLERY_DIR.is_symlink():
        raise ValueError("Gallery directory cannot be a symlink.")
    GALLERY_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gallery-stage-",dir=ROOT) as directory:
        stage=Path(directory);references=[]
        for spec in (*REFERENCES,*QUERIES):
            data=chosen[spec.token]
            (stage/spec.filename).write_bytes(data)
            photo=asset_image(data,spec.token)
            if spec in REFERENCES:
                vector=engine.embed(photo,spec.token)
                references.append({**spec.metadata(),"embedding":vector.tolist()})
        doc={"schema_version":1,"source":source_metadata(),"model_hashes":MODEL_HASHES,
             "references":references,"queries":[spec.metadata() for spec in QUERIES]}
        (stage/"index.json").write_text(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n")
        GalleryIndex.load(engine,stage)
        # Asset bytes are immutable/checksummed; publish the index only last.
        for spec in (*REFERENCES,*QUERIES):
            os.replace(stage/spec.filename,GALLERY_DIR/spec.filename)
        os.replace(stage/"index.json",GALLERY_DIR/"index.json")

def main():
    parser=argparse.ArgumentParser(description="Install or validate the bounded fictional gallery sample.")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download-public",action="store_true",help="Explicitly permit bounded reads from the pinned public dataset.")
    mode.add_argument("--verify-local",action="store_true",help="Validate an existing synthetic gallery without a network request.")
    args=parser.parse_args()
    engine=FaceEngine()
    try:
        index=GalleryIndex.load(engine)
        print(f"Verified local fictional gallery: {len(index.references)} references; {len(index.queries)} examples. No download needed.")
        return
    except (ValueError,OSError):
        if args.verify_local:raise SystemExit("Gallery not installed or invalid. Use --download-public to install the fixed sample.")
    try:
        chosen,number,requests=extract_crops()
        install(engine,chosen)
        print(f"Installed {len(REFERENCES)} fictional references and {len(QUERIES)} fixed query examples.")
        print(f"Dataset range bytes requested: {number:,} in {requests} requests (cap {MAX_TOTAL_BYTES:,}). Full shard was not downloaded.")
        print(f"Source: {DATASET} @ {REVISION}, CC BY 4.0, upstream crop bytes verified.")
    except Exception as error:
        raise SystemExit(f"Gallery setup failed; no fallback full-dataset or real-person download attempted. {type(error).__name__}: {error}") from None
if __name__=="__main__":main()
