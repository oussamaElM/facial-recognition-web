"""Fixed, synthetic-only gallery. No arbitrary gallery or query upload endpoints."""
from __future__ import annotations
import base64
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .engine import FaceEngine, InputError, MODEL_HASHES, decode_image, decision_score

DATASET = "willalexm/synthetic-identity-faces"
SOURCE = "https://huggingface.co/datasets/" + DATASET
REVISION = "871946d0dfd1fb9a1ff82df644d3729386fb68a8"
SHARD = "data/train-00000-of-00007.parquet"
SHARD_SIZE = 1839802394
SHARD_LFS_SHA256 = "62e0fb10942583ef6f027eeffef6b81a382070496c4ba5cf874c5b9b8a219206"
ROW_GROUP = 0
ROW_GROUP_ROWS = 135
COLUMNS = ["crop","identity","var","is_base","split","label_source"]
GALLERY_DIR = Path(__file__).resolve().parents[1] / "gallery-data"
INDEX_LIMIT = 128 * 1024
ASSET_LIMIT = 64 * 1024
EMBEDDING_SIZE = 128
UNKNOWN_MAX = .35
MATCH_MIN = .60
MARGIN_MIN = .12

@dataclass(frozen=True)
class Selection:
    token: str
    identity: str
    variant: str
    row: int
    sha256: str
    title: str

    @property
    def filename(self) -> str:
        return self.token + ".img"

    def metadata(self) -> dict:
        return {"token":self.token,"identity":self.identity,"variant":self.variant,
                "row":self.row,"sha256":self.sha256}

REFERENCES = (
    Selection("reference-a","id0000","base",0,"238655e38cb5addcf02096d3592fe0ee580ac050c897e408062ac9c646caf76f","Reference A"),
    Selection("reference-b","id0001","base",22,"45f1a3b4a28fd078acacb54db44c0edd7d7434c656bc07452c3001e8c2963778","Reference B"),
    Selection("reference-c","id0005","base",46,"4030c82ad3581d227404a3d6f14977e6d809b59825cd020eb72841beeecd1833","Reference C"),
    Selection("reference-d","id0008","base",75,"d7fbdae37fc72455a2a163c5a8b8f665c4688f00346980a4d263f26aebd4ea2d","Reference D"),
)
QUERIES = (
    Selection("variant-a","id0000","v00",1,"6bf9b233fa0e30c9e3a6abc0be72dde1b5f4a590127415c4a138dfac125b576e","Variant A · different pose"),
    Selection("variant-b","id0001","v16",36,"7019a7df945d8e9d5f15bebc689212c3b8296e227ae788d8c43fbec3a2481844","Variant B · webcam-style"),
    Selection("variant-c","id0005","v01",48,"c08aedf2a872995e6905cc5bf0dead2e000d95ed6e888479cc1b1a30e24f4369","Variant C · different pose"),
    Selection("variant-d","id0008","v04",80,"541dbd9b5d998dad51edb0b034aa9ff9752c49ee7fa10713d61a3bc16441f8dd","Variant D · looking up"),
    Selection("challenging","id0001","v01",24,"ff82a0f6b2c41ee2d6aa061a65ab11f191524887c486d078d959090404708dc7","Challenging variant · difficult pose"),
    Selection("held-out","id0009","base",106,"9b033799f0da55847b32412a81e44eab8ebf4ef362d36dc2777c448ecf759110","Held-out fictional portrait · not enrolled"),
)
QUERY_BY_TOKEN = {entry.token:entry for entry in QUERIES}

def source_metadata() -> dict:
    return {"dataset":DATASET,"revision":REVISION,"shard":SHARD,"shard_size":SHARD_SIZE,
            "shard_lfs_sha256":SHARD_LFS_SHA256,"row_group":ROW_GROUP,"columns":COLUMNS,"license":"CC BY 4.0"}

def read_limited(path: Path, maximum: int) -> bytes:
    if not path.is_file() or path.is_symlink():
        raise ValueError("Required fixed gallery file is missing or not a regular file.")
    with path.open("rb") as file:
        data = file.read(maximum+1)
    if not data or len(data)>maximum:
        raise ValueError("Gallery file size is invalid.")
    return data

def check_asset(data: bytes, selection: Selection) -> bytes:
    if not 0<len(data)<=ASSET_LIMIT or hashlib.sha256(data).hexdigest()!=selection.sha256:
        raise ValueError(f"Synthetic asset checksum/size mismatch: {selection.token}")
    return data

def asset_format(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    raise ValueError("Unexpected gallery asset format.")

def asset_image(raw: bytes, token: str):
    asset_format(raw)
    image = decode_image(base64.b64encode(raw).decode("ascii"), token)
    if image.shape != (112,112,3):
        raise ValueError("Unexpected fixed synthetic crop dimensions.")
    return image

def no_duplicates(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("Duplicate key in gallery index.")
        out[k]=v
    return out

def no_constants(value):
    raise ValueError("Non-finite value in gallery index.")

def normalized_vector(values) -> np.ndarray:
    if not isinstance(values,list) or len(values)!=EMBEDDING_SIZE or any(
        isinstance(v,bool) or not isinstance(v,(float,int)) or abs(v)>1.001 for v in values
    ):
        raise ValueError("Invalid gallery vector type or size.")
    data=np.asarray(values,dtype=np.float64)
    if not np.isfinite(data).all() or not math.isclose(float(np.linalg.norm(data)),1.0,abs_tol=.001):
        raise ValueError("Non-finite or non-normalized gallery vector.")
    return data

def rank(query: np.ndarray, gallery: tuple[tuple[str,np.ndarray],...]) -> dict:
    if len(gallery)<2 or len({entry[0] for entry in gallery})!=len(gallery):
        raise ValueError("At least two unique fictional reference IDs are required.")
    q=normalized_vector(query.tolist())
    candidates=sorted(((decision_score(float(q@normalized_vector(vec.tolist()))),identity)
                       for identity,vec in gallery),key=lambda x:(-x[0],x[1]))
    best,identity=candidates[0];second=candidates[1][0]
    margin=round(best-second,5)
    if best<=UNKNOWN_MAX:
        outcome="unknown"
    elif best>=MATCH_MIN and margin>=MARGIN_MIN:
        outcome="gallery_match"
    else:
        outcome="uncertain"
    return {"outcome":outcome,"fictional_id":identity if outcome=="gallery_match" else None,
            "cosine_similarity":best,"second_score":second,"margin":margin,
            "thresholds":{"unknown_max":UNKNOWN_MAX,"match_min":MATCH_MIN,"margin_min":MARGIN_MIN},
            "reference_count":len(gallery),
            "limitations":"Fictional sample similarity only; not a real person's identity or a probability."}

class GalleryIndex:
    def __init__(self, references, queries):
        self.references=references
        self.queries=queries

    @classmethod
    def load(cls, engine: FaceEngine, root: Path=GALLERY_DIR):
        if root.is_symlink():
            raise ValueError("Gallery directory cannot be a symbolic link.")
        raw=read_limited(root/"index.json",INDEX_LIMIT)
        doc=json.loads(raw,object_pairs_hook=no_duplicates,parse_constant=no_constants)
        if not isinstance(doc,dict) or set(doc)!={"schema_version","source","model_hashes","references","queries"} or type(doc["schema_version"]) is not int or doc["schema_version"]!=1 or doc["source"]!=source_metadata() or doc["model_hashes"]!=MODEL_HASHES:
            raise ValueError("Gallery provenance or model mismatch.")
        if not isinstance(doc["references"],list) or len(doc["references"])!=len(REFERENCES) or doc["queries"]!=[q.metadata() for q in QUERIES]:
            raise ValueError("Gallery selection does not match the fixed fictional allowlist.")
        refs=[]
        for spec, record in zip(REFERENCES,doc["references"]):
            if not isinstance(record,dict) or set(record)!=set(spec.metadata())|{"embedding"} or any(record[k]!=v for k,v in spec.metadata().items()):
                raise ValueError("Gallery reference ID/metadata mismatch.")
            embedded=normalized_vector(record["embedding"])
            data=check_asset(read_limited(root/spec.filename,ASSET_LIMIT),spec)
            # Re-derive from checksum-pinned synthetic reference crops. An edited
            # local index cannot turn this into an arbitrary biometric database.
            verified=engine.embed(asset_image(data,spec.token),spec.token)
            if float(verified@embedded)<.9999:
                raise ValueError("Gallery vector does not match its fixed synthetic crop.")
            refs.append((spec.identity,verified))
        queries={}
        for spec in QUERIES:
            data=check_asset(read_limited(root/spec.filename,ASSET_LIMIT),spec)
            asset_image(data,spec.token)  # validate format/dimensions/opacity
            queries[spec.token]=(data,asset_format(data))
        return cls(tuple(refs),queries)

    def metadata(self):
        return {"ready":True,"dataset":DATASET,"source":SOURCE,"revision":REVISION,"license":"CC BY 4.0",
                "reference_count":len(self.references),"queries":[{"token":q.token,"title":q.title,
                    "preview":"/api/gallery/query/"+q.token} for q in QUERIES]}

    def query_asset(self,token):
        if not isinstance(token,str) or token not in QUERY_BY_TOKEN:
            raise InputError("invalid_query","Choose one of the fixed fictional gallery examples.")
        return self.queries[token]

    def lookup(self,engine,token):
        raw,_=self.query_asset(token)
        feature=engine.embed(asset_image(raw,token),token)
        return rank(feature,self.references)
