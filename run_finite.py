import argparse
from src.run_raw import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/raw-finite.json')
    p.add_argument('--out',required=True);a=p.parse_args();run(a.config,a.out)
