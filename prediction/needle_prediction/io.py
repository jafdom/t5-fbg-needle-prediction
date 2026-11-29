from pathlib import Path
from contextlib import closing
import copy, json, math
from .core import file_sha, load_osa_parser
from .config import digest, validate_config
from .errors import PredictionError
from .session import PredictionSession, DEPTH_ATOL_MM, predict

def _constant(value): raise ValueError('Non-finite JSON constant: '+value)
def _pairs(items):
    result={}
    for k,v in items:
        if k in result: raise ValueError('Duplicate JSON key: '+k)
        result[k]=v
    return result
def loads(text): return json.loads(text,parse_constant=_constant,object_pairs_hook=_pairs)
def read_json(path): return loads(Path(path).read_text(encoding='utf-8-sig'))

def jsonl(path, *, first_line=1):
    p=Path(path)
    with p.open('r',encoding='utf-8-sig',newline='') as f:
        for line_index,line in enumerate(f,1):
            if line_index<first_line: continue
            if not line.endswith('\n'): raise PredictionError('PARTIAL_JSONL_LINE',str(line_index),status='INVALID')
            if not line.strip(): raise PredictionError('EMPTY_JSONL_LINE',str(line_index),status='INVALID')
            try: item=loads(line)
            except (ValueError,TypeError) as exc: raise PredictionError('INVALID_JSONL',str(line_index)+': '+str(exc),status='INVALID') from exc
            if not isinstance(item,dict): raise PredictionError('JSONL_OBJECT_REQUIRED',str(line_index),status='INVALID')
            yield item,dict(file=str(p),line=line_index)

def frame_key(x):
    keys=('processing_session_id','bridge_session','bridge_sequence')
    if any(x.get(k) is None for k in keys): raise PredictionError('QT_FRAME_IDENTITY_MISSING',status='INVALID')
    return tuple(str(x[k]) for k in keys)

def qt_observation(row, ref, movement, motion_ref=None):
    """Shared normalization for the R01 sidecar and R02 journal adapter."""
    key=frame_key(row)
    stations=row.get('stations',[])
    if not isinstance(stations,list) or len(stations)!=3 or any(not isinstance(s,dict) for s in stations):
        raise PredictionError('QT_THREE_STATION_RECORD_REQUIRED',status='INVALID')
    result=dict(schema='PRED_R01_OBSERVATION_V1',record_id=':'.join(key),data_kind='REAL',
        time_s=movement.get('time_s'),time_domain=movement.get('time_domain'),
        actual_depth_mm=movement.get('actual_depth_mm'),motion_status=movement.get('motion_status'),
        curvature_per_m=row.get('signed_plane_curvature_per_m'),
        station_ids=['qt.station'+str(s.get('software_station')) for s in stations],
        valid_for_model_observation=row.get('valid_for_model_observation'),
        validity_reasons=row.get('validity_reasons',[]),
        source=dict(curvature=ref,qt_frame_identity=list(key),motion=motion_ref,
            registration_sha256=row.get('interface_config_sha256'),matrix_sha256=row.get('matrix_file_sha256')),
        qt_interface=dict(interface_config_sha256=row.get('interface_config_sha256'),
            matrix_file_sha256=row.get('matrix_file_sha256'),geometry_version=row.get('geometry_version')),
        effective_gauge_length_mm=[s.get('effective_gauge_length_mm') for s in stations],
        _identity_content=dict(curvature=row,motion=movement))
    if movement.get('source') is not None:
        result['source']['motion_origin']=copy.deepcopy(movement['source'])
    native_motion = row.get('motion_feedback_reference') or {}
    if native_motion.get('backend') == 'TENG_SINGLE_OWNER':
        result['source']['control_format'] = 'M2'
    try: result['sequence']=int(row['bridge_sequence'])
    except (TypeError,ValueError): raise PredictionError('INVALID_BRIDGE_SEQUENCE',status='INVALID')
    result['original_measurement_time']=row.get('measurement_time')
    result['_input_ref']=ref
    return result


def records(path,motion_path=None):
    motion=iter(jsonl(motion_path)) if motion_path else None
    for row,ref in jsonl(path):
        schema=row.get('schema')
        if schema=='PRED_R01_OBSERVATION_V1':
            if motion_path: raise PredictionError('MOTION_SIDECAR_ONLY_FOR_QT_EXPORT',status='INVALID')
            result=copy.deepcopy(row)
            if 'curvature_per_mm' in result and 'curvature_per_m' not in result:
                raise PredictionError('CURVATURE_UNIT_MUST_BE_PER_M',status='INVALID')
        elif schema=='T5_FBG_CURVATURE_V1':
            key=frame_key(row); movement={}; motion_ref=None
            if motion is not None:
                try: movement,motion_ref=next(motion)
                except StopIteration: raise PredictionError('ALIGNED_MOTION_RECORD_MISSING',details=[list(key)])
                if movement.get('schema')!='PRED_R01_MOTION_V1' or frame_key(movement)!=key:
                    raise PredictionError('MOTION_FRAME_IDENTITY_MISMATCH',status='INVALID')
                if movement.get('alignment_verified') is not True:
                    raise PredictionError('TIME_DEPTH_ALIGNMENT_NOT_VERIFIED')
            result=qt_observation(row,ref,movement,motion_ref)
        else: raise PredictionError('UNSUPPORTED_RECORD_SCHEMA',str(schema),status='INVALID')
        result['_input_ref']=ref
        yield result

def record_readiness(o):
    reasons=[]
    for k in ('actual_depth_mm','time_s'):
        v=o.get(k)
        if v is None: reasons.append('MISSING_'+k.upper())
        elif isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v): reasons.append('INVALID_'+k.upper())
    if not o.get('time_domain'): reasons.append('MISSING_ALIGNED_TIME_DOMAIN')
    if o.get('valid_for_model_observation') is not True: reasons.append('OBSERVATION_NOT_VALID_FOR_MODEL')
    y=o.get('curvature_per_m')
    if not isinstance(y,list) or len(y)!=3 or any(v is None for v in y): reasons.append('SIGNED_CURVATURE_UNAVAILABLE')
    elif any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in y): reasons.append('INVALID_CURVATURE')
    return reasons

def inspect_input(path,config=None,motion_path=None):
    p=Path(path)
    if p.is_dir(): return inspect_nine_peaks(p)
    counts={}; n=0; first=last=None
    for o in records(p,motion_path):
        n+=1; first=first or o['_input_ref']; last=o['_input_ref']
        for reason in record_readiness(o): counts[reason]=counts.get(reason,0)+1
    config_error=None
    if config is not None:
        try: validate_config(config)
        except PredictionError as exc: config_error=exc.as_dict()
    else: counts['MODEL_CONFIGURATION_NOT_PROVIDED']=1
    if not n: raise PredictionError('EMPTY_INPUT',status='INVALID')
    ready=not counts and config_error is None
    return dict(schema='PRED_R01_INSPECTION_V1',status='READY_FOR_REPLAY' if ready else 'NOT_READY',
        frames=n,input_sha256=file_sha(p),first_input=first,last_input=last,
        reason_counts=counts,configuration_issue=config_error,hardware_access=False,
        note='READY_FOR_REPLAY is structural readiness; ordered replay performs motion/domain checks')

def inspect_nine_peaks(path):
    p=Path(path); bridge=load_osa_parser(); all_labels=[]; counts={}; hashes={}; indices={}
    for channel in (11,12,13):
        files=sorted(p.glob(f'CH_{channel}_*.txt'))
        if not files: raise PredictionError('MISSING_OSA_CHANNEL',str(channel),status='INVALID')
        labels=[]; ix=[]
        for f in files:
            offset=0; hashes[f.name]=file_sha(f)
            with f.open('rb') as stream:
                for i,line in enumerate(stream,1):
                    if not line.endswith(b'\n'): raise PredictionError('PARTIAL_OSA_LINE',f.name+':'+str(i),status='INVALID')
                    try: row=bridge.parse_row(line.rstrip(b'\r\n'),channel,str(f),offset)
                    except ValueError as exc: raise PredictionError('OSA_PARSE_ERROR',f.name+':'+str(i)+':'+str(exc),status='INVALID') from exc
                    labels.append(row.text_time); ix.append(dict(file=f.name,line=i,byte_offset=offset)); offset+=len(line)
        counts[str(channel)]=len(labels); all_labels.append(labels); indices[str(channel)]=ix
    matched=all_labels[0]==all_labels[1]==all_labels[2]
    if not matched: raise PredictionError('OSA_TRIPLET_LABEL_MISMATCH',status='INVALID')
    if not all_labels[0]: raise PredictionError('EMPTY_INPUT',status='INVALID')
    return dict(schema='PRED_R01_INSPECTION_V1',status='NOT_READY',classification='HISTORICAL_NINE_PEAKS_PARSE_ONLY',
        parser='BYTE_IDENTICAL_EXISTING_BRIDGE_PARSE_ROW',channel_rows=counts,nine_peak_frames=len(all_labels[0]),
        triplet_text_labels_match=matched,source_sha256=hashes,raw_indices=indices,
        unavailable=['VALID_ACTUAL_DEPTH','ALIGNED_MOTION_TIME','ACCEPTED_SIGNED_CURVATURE',
            'CONTACT_ZERO','REAL_GEOMETRY_AND_PHYSICAL_MODEL_PARAMETERS'],predictions=None,
        osa_text_clock='UNVERIFIED_SOFTWARE_LABEL_NOT_HARDWARE_SAMPLE_TIME',hardware_access=False)

def replay(config,path,origin_mm,horizons_mm=(5.,10.,20.),motion_path=None, *, future_plan=None):
    with closing(records(path,motion_path)) as iterator:
        try: first=next(iterator)
        except StopIteration: raise PredictionError('EMPTY_INPUT',status='INVALID')
        try: session=PredictionSession(config)
        except PredictionError as exc:
            exc.details=[*exc.details,dict(first_observation_issues=record_readiness(first),source=first['_input_ref'])]
            raise
        from .config import number
        number(origin_mm,'origin_mm')
        def accept(o):
            d=o.get('actual_depth_mm')
            if isinstance(d,(int,float)) and not isinstance(d,bool) and d>origin_mm+DEPTH_ATOL_MM:
                raise PredictionError('ORIGIN_NOT_OBSERVED')
            try: session.update(o)
            except PredictionError as exc:
                exc.details=[*exc.details,dict(failed_input=o.get('_input_ref'),record_id=o.get('record_id'),
                    consumed_observations=len(session.input_indices),last_committed_depth_mm=session.depth_mm,
                    accepted_prefix_sha256=session._prefix.hexdigest(),audit=session.audit)]
                raise
            return session.depth_mm is not None and abs(session.depth_mm-origin_mm)<=DEPTH_ATOL_MM
        found=accept(first)
        if not found:
            for o in iterator:
                if accept(o): found=True; break
        if not found: raise PredictionError('ORIGIN_NOT_OBSERVED')
    snapshot=session.freeze(origin_mm)
    receipt=predict(snapshot,horizons_mm,future_plan=future_plan)
    receipt['requested_origin_mm']=origin_mm
    return receipt,snapshot
