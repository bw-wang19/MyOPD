from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import json, subprocess, shutil, re

wheel_dir=Path('work/wheels')
parts_dir=Path('work/wheel-segments')
chunk=32 * 1024**2

def package(name, version):
    with urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=20) as response:
        return json.load(response)

def compatible(data):
    for file in data['urls']:
        name=file['filename']
        if re.search('-((cp312-cp312)|(cp38-abi3)|(py3-none))-.*linux.*x86_64[.]whl$',name):
            return file
    raise ValueError(data['info']['name'])

def segment(data,start):
    path=parts_dir/data['filename']/str(start)
    end=min(start+chunk,data['size'])-1
    if path.is_file() and path.stat().st_size==end+1-start:
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.part')
    result=subprocess.check_output(['curl','-fsSL','--retry','5','--retry-all-errors','--connect-timeout','20','--max-time','180','-r',f'{start}-{end}',data['url'],'-w','%{http_code}','-o',str(temp)],text=True)
    if result!='206' or temp.stat().st_size!=end+1-start:
        raise ValueError((data['filename'],start,result,temp.stat().st_size))
    temp.replace(path)
    return path

def assemble(data, parts):
    name=data['filename']
    path=wheel_dir/name
    staged=path.with_suffix('.assembling')
    with staged.open('wb') as out:
        for part in parts:
            with part.result().open('rb') as src:
                shutil.copyfileobj(src,out,8*1024**2)
    digest=subprocess.check_output(['sha256sum',str(staged)],text=True).split()[0]
    if digest!=data['digests']['sha256']:
        raise ValueError(f'Bad checksum for {name}: {digest}')
    staged.replace(path)
    print(f'VERIFIED {name}',flush=True)

torch=package('torch','2.8.0')
versions=[('vllm','0.11.0'),('ray','2.51.1')]
for dep in torch['info']['requires_dist']:
    matched=re.match(r'((?:nvidia-[\w-]+)|triton)==([\d.]+)',dep)
    if matched:
        versions.append(matched.groups())
with ThreadPoolExecutor(max_workers=10) as meta_pool:
    found=meta_pool.map(lambda dep: compatible(package(*dep)),versions)
    files=sorted([compatible(torch),*(p for p in found if p['size']>32*1024**2)],key=lambda p:p['size'])
with ThreadPoolExecutor(max_workers=28) as pool:
    pending=[(f,[pool.submit(segment,f,start) for start in range(0,f['size'],chunk)]) for f in files if not (wheel_dir/f['filename']).exists()]
    for data, parts in pending:
        assemble(data,parts)
