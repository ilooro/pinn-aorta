"""Stage signed-index Ubuntu OpenFOAM runtime locally, without changing the WSL installation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlparse, unquote
from urllib.request import urlopen

from .three_frame_prepare import REPO


def linux(path):
    p=Path(path).resolve()
    return "/mnt/"+p.drive[0].lower()+"/"+p.as_posix()[3:]


def wsl(*args):
    return subprocess.check_output(["wsl","-d","Ubuntu","--",*args],text=True,encoding="utf-8")


def setup(directory):
    directory.mkdir(exist_ok=True,parents=True)
    cache=directory/"deb";cache.mkdir(exist_ok=True)
    sysroot=directory/"root";sysroot.mkdir(exist_ok=True)
    packages=[]
    listing=wsl("apt-get","--print-uris","--yes","--no-install-recommends","install","openfoam")
    entries=re.findall(r"^'([^']+)' (\S+) (\d+) ",listing,re.M)
    index=wsl("apt-cache","show","--no-all-versions",*[name.split("_")[0] for _,name,_ in entries])
    hashes={}
    for stanza in index.split("\n\n"):
        filename=re.search(r"^Filename: (\S+)",stanza,re.M)
        checksum=re.search(r"^SHA256: (\w+)",stanza,re.M)
        if filename and checksum:
            hashes[filename[1]]=checksum[1]
    for uri,name,size in entries:
        sha=hashes["pool/"+unquote(uri.split("/pool/",1)[1])]
        if urlparse(uri).hostname not in ("archive.ubuntu.com","security.ubuntu.com"):
            raise ValueError(uri)
        packages.append(dict(url=uri.replace("http:","https:"),file=name,size=int(size),sha256=sha))
    if not packages:raise RuntimeError("No packages in the Ubuntu index")
    def fetch(p):
        f=cache/p["file"]
        if not f.exists():
            with urlopen(p["url"],timeout=90) as response,f.with_suffix(".tmp").open("wb") as out:
                import shutil
                shutil.copyfileobj(response,out)
            f.with_suffix(".tmp").rename(f)
        with f.open("rb") as s:
            if hashlib.file_digest(s,"sha256").hexdigest()!=p["sha256"]:raise ValueError(f)
        print(f.name,flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(fetch,packages))
    (directory/"packages.json").write_text(json.dumps(packages,indent=2),encoding="utf8")
    for p in packages:
        wsl("dpkg-deb","-x",linux(cache/p["file"]),linux(sysroot))
    print("Ready",sysroot)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,default=REPO/"artifacts/target10/solver/foam_runtime")
    setup(parser.parse_args().directory)
