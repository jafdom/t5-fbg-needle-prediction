from pathlib import Path
import argparse, json, sys
import numpy as np
from . import __version__
from .errors import PredictionError
from .core import file_sha
from .io import read_json, inspect_input, replay

def write_json(path,value):
    tmp=path.with_suffix('.json.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)

def main(argv=None):
    ap=argparse.ArgumentParser(description='Offline SIM-C prediction and Qt journal adapter; no hardware access')
    sub=ap.add_subparsers(dest='command',required=True)
    for name in ('inspect','predict','adapt'):
        p=sub.add_parser(name); p.add_argument('--input',type=Path,required=True)
        p.add_argument('--config',type=Path,required=name in ('predict','adapt'))
        p.set_defaults(motion=None,control=None,alignment=None,calibration=None,control_start=None,m2_trial=None,future_plan=None)
        if name!='adapt': p.add_argument('--motion',type=Path)
        if name in ('inspect','adapt'): p.add_argument('--control',type=Path,required=name=='adapt')
        if name=='adapt':
            p.add_argument('--alignment',type=Path,required=True)
            p.add_argument('--calibration',type=Path,required=True)
            p.add_argument('--m2-trial',type=Path,help='Select the native M2 adapter with reviewed trial evidence')
            p.add_argument('--control-start',nargs=2,metavar=('FILE','LINE'),
                help='Original experiment-bound event file name and 1-based line; never renumber the journal')
        p.add_argument('--out',type=Path,required=True)
        if name in ('predict','adapt'):
            p.add_argument('--origin-mm',type=float,required=True)
        if name=='predict':
            p.add_argument('--horizons-mm',type=float,nargs='+',default=[5.,10.,20.])
            p.add_argument('--future-plan',type=Path,help='Consume a predeclared M2 constant-speed condition')
    args=ap.parse_args(argv)
    # Existing destinations are never changed, including previous failures.
    try: args.out.mkdir(parents=True,exist_ok=False)
    except FileExistsError:
        print(json.dumps(dict(status='INVALID',code='OUTPUT_ALREADY_EXISTS',output=str(args.out))),file=sys.stderr)
        return 1
    snapshot=None; config=None; sources={}
    try:
        for p in (args.input,args.config,args.motion,args.control,args.alignment,args.calibration,args.m2_trial,args.future_plan):
            if p is not None and p.is_file(): sources[str(p)]=file_sha(p)
        config=read_json(args.config) if args.config else None
        if args.command=='adapt':
            from .qt_motion import adapt_qt
            start=None if args.control_start is None else (args.control_start[0],int(args.control_start[1]))
            receipt,movement=adapt_qt(args.input,args.control,args.alignment,args.calibration,config,args.origin_mm,
                                     control_start=start,m2_trial=args.m2_trial)
        elif args.command=='inspect':
            if args.control is not None:
                if args.motion is not None: raise PredictionError('INSPECT_CONTROL_OR_MOTION',status='INVALID')
                from .qt_motion import inspect_qt_sources
                receipt=inspect_qt_sources(args.input,args.control,config)
            else: receipt=inspect_input(args.input,config,args.motion)
        else:
            if args.future_plan is not None and not args.future_plan.is_file():
                raise PredictionError('M2_FUTURE_PLAN_FILE_NOT_FOUND')
            future_plan=read_json(args.future_plan) if args.future_plan is not None else None
            if args.future_plan is not None and future_plan is None:
                raise PredictionError('M2_FUTURE_PLAN_SCHEMA_REQUIRED',status='INVALID')
            receipt,snapshot=replay(config,args.input,args.origin_mm,args.horizons_mm,args.motion,future_plan=future_plan)
        if any(file_sha(p)!=h for p,h in sources.items()):
            raise PredictionError('INPUT_CHANGED_DURING_RUN',status='INVALID')
        if args.command=='adapt':
            sidecar=args.out/'motion.jsonl'
            temporary=sidecar.with_suffix('.jsonl.partial')
            temporary.write_text(''.join(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n' for row in movement),encoding='utf-8')
            temporary.replace(sidecar)
            receipt['motion_file']='motion.jsonl'; receipt['motion_file_sha256']=file_sha(sidecar)
        if snapshot is not None:
            np.savez_compressed(args.out/'origin_posterior.npz',x=snapshot.x,P=snapshot.P,
                engine_config_json=np.array(snapshot.engine_config_json),config_json=np.array(snapshot.config_json),
                input_indices_json=np.array(snapshot.input_indices_json),depth_mm=np.array(snapshot.depth_mm),
                time_s=np.array(snapshot.time_s),state_sha256=np.array(snapshot.state_sha256),
                covariance_sha256=np.array(snapshot.covariance_sha256))
            receipt['origin_posterior_file']='origin_posterior.npz'
            receipt['origin_posterior_file_sha256']=file_sha(args.out/'origin_posterior.npz')
    except PredictionError as exc:
        receipt=dict(schema='PRED_R02_ADAPTATION_V1' if args.command=='adapt' else 'PRED_R01_RECEIPT_V1',
            **exc.as_dict(),predictions=None,hardware_access=False,qt_integration=False)
    except Exception as exc:
        receipt=dict(schema='PRED_R01_RECEIPT_V1',status='INVALID',code='INPUT_OR_IO_ERROR',message=str(exc),
            predictions=None,hardware_access=False,qt_integration=False)
    receipt['software_version']=__version__
    receipt['input_file_hashes']={**receipt.get('input_file_hashes',{}),**sources}
    receipt['config_file_sha256']=sources.get(str(args.config)) if args.config else None
    receipt['command']=args.command
    if args.command in ('predict','adapt'): receipt['requested_origin_mm']=args.origin_mm if np.isfinite(args.origin_mm) else None
    try: write_json(args.out/'receipt.json',receipt)
    except Exception as exc:
        # A serialization failure is itself recorded without emitting NaN/Inf.
        receipt=dict(schema='PRED_R01_RECEIPT_V1',status='INVALID',code='RECEIPT_WRITE_ERROR',message=str(exc),predictions=None)
        write_json(args.out/'failure.json',receipt)
    print(json.dumps(dict(status=receipt['status'],receipt=str(args.out/('failure.json' if receipt.get('code')=='RECEIPT_WRITE_ERROR' else 'receipt.json'))),ensure_ascii=False))
    return 0 if receipt['status'] in ('PREDICTED','READY_FOR_REPLAY') else 2 if receipt['status'] in ('NOT_READY','PARTIAL') else 1

if __name__=='__main__': sys.exit(main())
