import concurrent.futures as cf
import hashlib
from pathlib import Path
import shutil
import subprocess

root=Path('work/inputs/models')
chunk=128*(1024**2)
models=[
    ('deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B','ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562',3554214621,'58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945'),
    ('hbx/JustRL-DeepSeek-1.5B','0637e4096c789c67f9eecbe8355e0bdeddede1c2',3554214752,'1bedcdf243c4e2e633fa04c05617809cf6a1bbc1a07221609035f6347efecffb'),
]

def fetch(base, start, end, path):
    if path.is_file() and path.stat().st_size == end+1-start:
        return path
    temp=path.with_suffix('.partial')
    value=subprocess.check_output(['curl','-fsSL','--retry','3','--retry-all-errors','--http1.1','--connect-timeout','20','--max-time','250','-r',f'{start}-{end}',f'{base}?range={start}-{end}','-w','%{http_code}','-o',str(temp)],text=True)
    if value != '206' or temp.stat().st_size != end+1-start:
        raise RuntimeError((path,value,temp.stat().st_size))
    temp.replace(path)
    print(path,flush=True)
    return path

def schedule(pool, model):
    repo,revision,size,digest=model
    target=root/repo.split('/')[-1]/'model.safetensors'
    parts=Path('work/weight-segments')/target.parent.name
    parts.mkdir(parents=True,exist_ok=True)
    base=f'https://huggingface.co/{repo}/resolve/{revision}/model.safetensors'
    futures=[pool.submit(fetch,base,start,min(start+chunk,size)-1,parts/str(start)) for start in range(0,size,chunk)]
    return target,digest,futures

with cf.ThreadPoolExecutor(max_workers=24) as pool:
    pending=[schedule(pool, model) for model in models]
    for target,digest,futures in pending:
        if target.is_file():
            continue
        staged=target.with_suffix('.assembled')
        with staged.open('wb') as out:
            for item in futures:
                with item.result().open('rb') as f:
                    shutil.copyfileobj(f,out,8*1024**2)
        actual=subprocess.check_output(['sha256sum',str(staged)],text=True).split()[0]
        if actual != digest:
            raise RuntimeError(f'{staged}: expected {digest}, got {actual}')
        staged.replace(target)
        print(f'VERIFIED {target}',flush=True)
