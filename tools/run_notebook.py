"""Execute this repository's plain-Python notebooks without a Jupyter server.

Supports code and Markdown cells without IPython magics or rich displays.
Captures stdout/stderr, stores execution counts, stops on the first exception.
Run from the repository root. Existing outputs are never overwritten.
"""
import argparse, contextlib, io, json
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('notebook');p.add_argument('--output',required=True)
    a=p.parse_args();dest=Path(a.output)
    if dest.exists(): raise FileExistsError(dest)
    nb=json.loads(Path(a.notebook).read_text());ns={'__name__':'__main__'};count=0
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']!='code': continue
        count+=1;stdout=io.StringIO();stderr=io.StringIO()
        with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
            exec(compile(''.join(cell['source']),f'{a.notebook}:cell-{i}','exec'),ns)
        cell['execution_count']=count;cell['outputs']=[]
        for name,value in [('stdout',stdout.getvalue()),('stderr',stderr.getvalue())]:
            if value: cell['outputs'].append({'output_type':'stream','name':name,'text':value.splitlines(True)})
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(nb,indent=1)+'\n')
    print('Executed',count,'cells; saved',dest)
if __name__=='__main__':main()
