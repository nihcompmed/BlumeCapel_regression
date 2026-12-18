#!/usr/bin/env python3
"""Reader entry point. Run `python run.py list` to see available workflows."""
from pathlib import Path
import argparse,json,os,subprocess,sys,tempfile

ROOT=Path(__file__).resolve().parent

def environment():
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg',
               MPLCONFIGDIR=str(Path(tempfile.gettempdir())/'blumecapel-matplotlib'),
               NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir())/'blumecapel-numba'),
               PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'figures'),env.get('PYTHONPATH','')]),
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return env

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('list',help='List figure and experiment commands')
    f=sub.add_parser('figure',help='Regenerate a figure from the included inputs')
    f.add_argument('name');f.add_argument('--output',required=True,type=Path)
    e=sub.add_parser('experiment',help='Run a named experiment script; use --help after its name')
    e.add_argument('name');e.add_argument('arguments',nargs=argparse.REMAINDER)
    c=sub.add_parser('check',help='Run numerical and integrity checks')
    c.add_argument('--output',type=Path,required=True)
    d=sub.add_parser('demo',help='Run a small BC/VG example, separate from manuscript evidence')
    d.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    figs=json.loads((ROOT/'docs/figures.json').read_text())
    experiments={p.relative_to(ROOT/'experiments').with_suffix('').as_posix().replace('/','.'):p
                 for p in (ROOT/'experiments').rglob('*.py') if not p.name.startswith('_') and p.stem!='task003_core'}
    if args.command=='list':
        print('FIGURES')
        for item in figs:print(f"  {item['id']:13s} {item['title']}")
        print('\nEXPERIMENTS')
        for name in sorted(experiments):print(' ',name)
        print('\nExamples\n  python run.py figure main01 --output results/main01_v01\n  python run.py demo --output results/demo_v01\n  python run.py experiment diagnostics.run_path -- --help')
        return
    env=environment()
    if args.command=='figure':
        matches=[f for f in figs if f['id']==args.name]
        if not matches:parser.error('Unknown figure. Run python run.py list.')
        out=args.output.resolve()
        if out.exists():parser.error('Output exists. Choose a fresh versioned directory.')
        out.parent.mkdir(parents=True,exist_ok=True)
        env['BC_FIGURE_OUTPUT']=str(out)
        cmd=[sys.executable,'-B',str(ROOT/matches[0]['script'])]+[x.replace('{output}',str(out)) for x in matches[0]['args']]
    elif args.command=='experiment':
        if args.name not in experiments:parser.error('Unknown experiment. Run python run.py list.')
        extra=args.arguments[1:] if args.arguments[:1]==['--'] else args.arguments
        cmd=[sys.executable,'-B',str(experiments[args.name]),*extra]
    else:
        script='tests/check_release.py' if args.command=='check' else 'experiments/diagnostics/demo.py'
        cmd=[sys.executable,'-B',str(ROOT/script),'--output',str(args.output.resolve())]
    raise SystemExit(subprocess.run(cmd,cwd=ROOT,env=env).returncode)

if __name__=='__main__':main()
