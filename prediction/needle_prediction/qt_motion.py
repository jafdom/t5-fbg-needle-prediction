"""Offline Qt journal -> existing R01 motion sidecar. No clock matching or I/O to devices."""
from collections import Counter
from pathlib import Path
import struct
import zlib

from . import __version__
from .config import digest, number
from .core import file_sha
from .errors import PredictionError
from .io import frame_key, inspect_input, jsonl, qt_observation, read_json
from .session import DEPTH_ATOL_MM, PredictionSession


# Reused verbatim from tools/export_control.py::decode_status, Qt baseline eed003c9.
def decode_status(h):
 b=bytes.fromhex(h)
 if len(b)!=60 or b[:4]!=b'NST1' or struct.unpack_from('<HH',b,4)!=(1,60) or struct.unpack_from('<I',b,56)[0]!=zlib.crc32(b[:56]):raise ValueError('invalid NST1 length/version/CRC')
 axes=[struct.unpack_from('<HbBiii',b,20+16*i) for i in range(2)];flags=struct.unpack_from('<I',b,52)[0]
 return {'sequence':struct.unpack_from('<I',b,8)[0],'lower_steady_ns':struct.unpack_from('<Q',b,12)[0],'flags':flags,'wc':flags>>16,'axes':axes}


def control_files(path):
    p=Path(path)
    files=sorted(p.glob('control_*.jsonl')) if p.is_dir() else [p]
    if not files or any(not f.is_file() for f in files):
        raise PredictionError('CONTROL_JOURNAL_NOT_FOUND',str(p))
    return files


def control_rows(files,first_line=1):
    for index,path in enumerate(files):
        for row,ref in jsonl(path,first_line=first_line if index==0 else 1):
            yield row,dict(ref,file_name=path.name)


def feedback(row):
    try: d=decode_status(row['raw_hex'])
    except (KeyError,ValueError,TypeError,struct.error) as exc:
        raise PredictionError('INVALID_NST1',str(exc),status='INVALID') from exc
    expected=dict(lower_sequence=d['sequence'],wire_flags=d['flags'],
        insertion_actual_count=d['axes'][0][3],rotation_actual_count=d['axes'][1][3],
        lower_steady_ns_ms_resolution=d['lower_steady_ns'])
    if any(type(row.get(k)) is not int or row[k]!=v for k,v in expected.items()):
        raise PredictionError('NST1_LOG_FIELDS_MISMATCH',status='INVALID')
    d['pdo_valid']=bool(d['flags']&1) and d['wc']==6 and all(
        (a[2]&65)==65 and a[1]==8 for a in d['axes'])
    d['hardware']=bool(d['flags']&4) and not bool(d['flags']&2)
    return d


def inspect_qt_sources(curvature_path,control_path,config=None):
    """Inspect unpaired sources; readability is never a synchronization claim."""
    report=inspect_input(curvature_path,config)
    files=control_files(control_path); counts=Counter(); sessions=set(); experiments=set()
    pdo=hardware=depth=0; first=last=None
    hashes={str(p):file_sha(p) for p in files}
    for row,ref in control_rows(files):
        counts[row.get('event','MISSING_EVENT')]+=1
        sessions.add(row.get('control_session_id')); experiments.add(row.get('experiment_id'))
        if row.get('event')=='NST1':
            d=feedback(row); pdo+=d['pdo_valid']; hardware+=d['hardware']
            first=first or ref; last=ref
        depth+=row.get('actual_depth_mm') is not None
    curvature_experiments={row.get('experiment_id') for row,_ in jsonl(curvature_path)}
    issues=['EXPLICIT_ACCEPTED_FRAME_LINKS_REQUIRED','ACCEPTED_COUNT_MM_AND_CONTACT_ZERO_REQUIRED']
    if not experiments or None in experiments or '' in experiments or curvature_experiments!=experiments:
        issues.append('EXPERIMENT_IDENTITY_NOT_ESTABLISHED')
    if not counts['OPERATOR_CONTACT_ZERO_RECORDED_NOT_HOMING']: issues.append('CONTACT_ZERO_EVENT_MISSING')
    if not counts['calibration_import_read_only']: issues.append('MEASURED_CALIBRATION_IMPORT_MISSING')
    if not depth: issues.append('CALIBRATED_ACTUAL_DEPTH_NOT_PRESENT')
    if any(file_sha(p)!=sha for p,sha in hashes.items()):
        raise PredictionError('INPUT_CHANGED_DURING_RUN',status='INVALID')
    report.update(schema='PRED_R02_SOURCE_INSPECTION_V1',software_version=__version__,status='NOT_READY',
        control=dict(input_file_hashes=hashes,events=dict(counts),
            control_session_ids=sorted(s for s in sessions if isinstance(s,str)),
            experiment_ids=sorted(s for s in experiments if isinstance(s,str)),
            pdo_valid_frames=pdo,hardware_flag_frames=hardware,nonnull_depth_rows=depth,
            first_feedback=first,last_feedback=last),
        curvature_experiment_ids=sorted(s for s in curvature_experiments if isinstance(s,str)),
        adaptation_issues=issues,predictions=None,
        real_prediction_accuracy='NOT_VERIFIED',
        note='Source inspection only; clocks and experiments are not matched automatically')
    return report


def _integer(value,name):
    if type(value) is not int:
        raise PredictionError('INTEGER_REQUIRED',name,status='INVALID')
    return value


def _calibration(path,config):
    c=read_json(path); sha=file_sha(path)
    if config['evidence']['depth_calibration']['sha256']!=sha:
        raise PredictionError('DEPTH_CALIBRATION_EVIDENCE_MISMATCH',status='INVALID')
    if c.get('status')!='MEASURED_VERIFIED' or c.get('source_kind')!='PHYSICAL_MEASUREMENT' or c.get('operator_reviewed') is not True:
        raise PredictionError('MEASURED_COUNT_MM_REQUIRED')
    scale=number(c.get('insertion_signed_counts_per_mm'),'insertion_signed_counts_per_mm')
    if scale==0: raise PredictionError('INVALID_COUNT_MM',status='INVALID')
    if not c.get('mechanical_config_id'): raise PredictionError('MECHANICAL_ID_REQUIRED')
    limits=c.get('reviewed_count_limits')
    if not isinstance(limits,list) or len(limits)!=2 or any(type(v) is not int for v in limits) or limits[0]>=limits[1]:
        raise PredictionError('CALIBRATION_COUNT_RANGE_REQUIRED')
    # Reuse Qt's accepted measurement files; do not fit another calibration here.
    proof={str(path):sha}
    for name in ('evidence','details'):
        filename=c.get(name+'_file')
        p=Path(path).parent/filename if isinstance(filename,str) and filename else None
        if p is None or not p.is_file() or file_sha(p)!=c.get(name+'_sha256'):
            raise PredictionError('CALIBRATION_SOURCE_HASH_MISMATCH',name,status='INVALID')
        proof[str(p)]=file_sha(p)
    return scale,limits,sha,proof


def adapt_qt(curvature_path,control_path,alignment_path,calibration_path,config,origin_mm,*,control_start=None,m2_trial=None):
    """Return (receipt, motion_rows). Only an accepted causal prefix is returned.

    The config's contact_zero SHA binds the canonical native zero event; its
    time_depth_alignment SHA binds the canonical list of consumed link rows.
    These are external acceptance declarations, not software-certified physics.
    Optional control_start=(original file name, 1-based bound-event line) selects
    one trial in a mixed journal. Reading ends at the origin within that binding.
    Providing m2_trial selects the native TENG adapter and requires control_start.
    """
    if m2_trial is not None:
        from .m2_motion import adapt_m2
        return adapt_m2(curvature_path, control_path, alignment_path, calibration_path, config,
                        origin_mm, control_start=control_start, trial_path=m2_trial)
    origin=number(origin_mm,'origin_mm')
    session=PredictionSession(config)  # Existing R01 physical/model admission.
    if session.config['data_kind']!='REAL':
        raise PredictionError('QT_JOURNAL_REQUIRES_REAL_CONFIGURATION',status='INVALID')
    scale,limits,cal_sha,proof=_calibration(calibration_path,session.config)
    files=control_files(control_path)
    first_line=1
    if control_start is not None:
        if not isinstance(control_start,(tuple,list)) or len(control_start)!=2:
            raise PredictionError('CONTROL_START_FILE_AND_LINE_REQUIRED',status='INVALID')
        name,first_line=control_start
        _integer(first_line,'control_start line')
        names=[p.name for p in files]
        if first_line<1 or name not in names:
            raise PredictionError('CONTROL_START_NOT_FOUND',status='INVALID')
        files=files[names.index(name):]
    sources={str(p):file_sha(p) for p in [Path(curvature_path),Path(alignment_path),*files]}
    sources.update(proof)
    stream=iter(control_rows(files,first_line)); links=iter(jsonl(alignment_path))
    zero=zero_ref=import_ref=current=None; generation=None; active_sha=None; scope=None
    processing_id=None
    used_links=[]; movements=[]; selected=[]; last_feedback=last_sample=None; seen_inputs={}; start_ref=None
    try:
        for row,curv_ref in jsonl(curvature_path):
            if row.get('schema')!='T5_FBG_CURVATURE_V1':
                raise PredictionError('QT_CURVATURE_SCHEMA_REQUIRED',status='INVALID')
            try: link,link_ref=next(links)
            except StopIteration: raise PredictionError('FRAME_LINK_MISSING')
            if link.get('schema')!='PRED_R02_FRAME_LINK_V1' or frame_key(link)!=frame_key(row):
                raise PredictionError('FRAME_LINK_IDENTITY_MISMATCH',status='INVALID')
            experiment=link.get('experiment_id'); control_id=link.get('control_session_id')
            if not isinstance(experiment,str) or not experiment or row.get('experiment_id')!=experiment or not isinstance(control_id,str) or not control_id:
                raise PredictionError('EXPERIMENT_IDENTITY_MISMATCH')
            gen=_integer(link.get('generation'),'generation')
            sequence=_integer(link.get('lower_sequence'),'lower_sequence')
            line=_integer(link.get('control_line'),'control_line')
            target=(link.get('control_file'),line)
            identity=(experiment,control_id,gen)
            if scope is None:
                scope=identity
                processing_id=row['processing_session_id']
            if scope!=identity: raise PredictionError('CONTROL_SCOPE_CHANGED')
            if row['processing_session_id']!=processing_id:
                raise PredictionError('CONTROL_SCOPE_CHANGED','Curvature processing session changed within the trial',
                    details=[curv_ref,link_ref])
            number(link.get('time_s'),'aligned time_s')
            if link.get('time_domain')!=session.config['time_domain']:
                raise PredictionError('TIME_DOMAIN_MISMATCH')
            # Exact repeated FBG identities must retain identical normalized input.
            content=digest(dict(curvature=row,link=link))
            key=frame_key(row)
            if key in seen_inputs:
                before,movement=seen_inputs[key]
                if before!=content: raise PredictionError('CONFLICTING_DUPLICATE_ID',status='INVALID')
            else:
                while current is None or (current[1]['file_name'],current[1]['line'])!=target:
                    first_control=current is None
                    try: current=next(stream)
                    except StopIteration: raise PredictionError('CONTROL_REFERENCE_NOT_FOUND',details=[link_ref])
                    event,event_ref=current
                    if (event.get('control_session_id'),event.get('experiment_id'))!=(control_id,experiment):
                        raise PredictionError('CONTROL_SESSION_OR_EXPERIMENT_MISMATCH',details=[event_ref])
                    kind=event.get('event')
                    if first_control and control_start is not None:
                        if (event_ref['file_name'],event_ref['line'])!=(files[0].name,first_line):
                            raise PredictionError('CONTROL_START_NOT_FOUND',status='INVALID')
                        if kind!='EXPERIMENT_RECORD_BOUND':
                            raise PredictionError('CONTROL_START_NOT_EXPERIMENT_BOUND',status='INVALID')
                    if kind=='EXPERIMENT_RECORD_ENDED':
                        raise PredictionError('CONTROL_SCOPE_CHANGED','Experiment ended before the requested origin',
                            details=[dict(event_ref,event=kind)])
                    if kind=='EXPERIMENT_RECORD_BOUND':
                        # Legacy scans may reach their first binding after setup metadata,
                        # but must not carry earlier trial evidence across that event.
                        if start_ref is not None or import_ref is not None or last_sample is not None:
                            raise PredictionError('CONTROL_SCOPE_CHANGED','Binding changed during the trial history',
                                details=[dict(event_ref,event=kind)])
                        binding=event.get('binding')
                        if not isinstance(binding,dict) or any(binding.get(k)!=v for k,v in (
                            ('experiment_id',experiment),('control_session_id',control_id),
                            ('processing_session_id',processing_id),('generation_at_binding',gen))):
                            raise PredictionError('CONTROL_BINDING_MISMATCH',status='INVALID')
                        _integer(binding.get('generation_at_binding'),'generation_at_binding')
                        generation=gen
                        start_ref=dict(event_ref,record_sha256=digest(event))
                    if event.get('processing_session_id') not in (None,processing_id):
                        raise PredictionError('CONTROL_SCOPE_CHANGED','Control event belongs to another processing session',
                            details=[dict(event_ref,event=kind,processing_session_id=event['processing_session_id'])])
                    if kind=='connection_generation':
                        new_gen=_integer(event.get('generation'),'connection_generation')
                        if zero is not None and new_gen!=generation: raise PredictionError('CONNECTION_CHANGED_AFTER_CONTACT_ZERO')
                        if new_gen!=generation: last_feedback=last_sample=None
                        generation=new_gen
                    if kind in ('calibration_import_read_only','THEORY_UNITS_IMPORTED_NOT_PHYSICALLY_CALIBRATED'):
                        if zero is not None: raise PredictionError('CALIBRATION_CHANGED_AFTER_CONTACT_ZERO')
                        active_sha=event.get('sha256')
                        import_ref=dict(event_ref,record_sha256=digest(event)) if kind=='calibration_import_read_only' and event.get('readout_verified') is True and event.get('position_scale_verified') is True else None
                    if kind=='OPERATOR_CONTACT_ZERO_RECORDED_NOT_HOMING':
                        if zero is not None: raise PredictionError('CONTACT_ZERO_CHANGED')
                        if import_ref is None or active_sha!=cal_sha or event.get('calibration_sha256')!=cal_sha:
                            raise PredictionError('CALIBRATION_NOT_ACTIVE_AT_CONTACT_ZERO')
                        if session.config['evidence']['contact_zero']['sha256']!=digest(event):
                            raise PredictionError('CONTACT_ZERO_EVIDENCE_MISMATCH',status='INVALID')
                        zero=_integer(event.get('contact_zero_count'),'contact_zero_count'); zero_ref=dict(event_ref,record_sha256=digest(event))
                        if generation!=gen: raise PredictionError('CONTACT_ZERO_GENERATION_MISMATCH')
                        if last_sample is None or last_sample['sequence']!=event.get('lower_sequence') or last_sample['axes'][0][3]!=zero or not last_sample['pdo_valid'] or not last_sample['hardware']:
                            raise PredictionError('CONTACT_ZERO_FEEDBACK_MISMATCH')
                    if kind=='NST1':
                        data=feedback(event)
                        valid_order=last_feedback is None or event.get('generation')!=last_feedback[0] or (
                            data['sequence']>last_feedback[1] and data['lower_steady_ns']>last_feedback[2])
                        if zero is not None and data['axes'][1][2]&16:
                            raise PredictionError('UNSUPPORTED_MOTION',details=['ROTATING',event_ref])
                        if valid_order:
                            last_feedback=(event.get('generation'),data['sequence'],data['lower_steady_ns'])
                            last_sample=data
                    if event_ref['file_name']==target[0] and event_ref['line']>line:
                        raise PredictionError('CONTROL_REFERENCE_NOT_FORWARD',status='INVALID')
                event,event_ref=current
                if event.get('event')!='NST1' or event.get('generation')!=gen or event.get('lower_sequence')!=sequence:
                    raise PredictionError('CONTROL_REFERENCE_IDENTITY_MISMATCH',status='INVALID')
                data=feedback(event)
                if not valid_order or not data['pdo_valid'] or not data['hardware'] or data['flags']&32 or any(a[0]&8 for a in data['axes']):
                    raise PredictionError('CONTROL_FEEDBACK_NOT_VALID_FOR_MODEL',details=[event_ref])
                if number(event.get('qt_queue_age_ms'),'qt_queue_age_ms',nonnegative=True)>=500:
                    raise PredictionError('CONTROL_FEEDBACK_STALE',details=[event_ref])
                if zero is None: raise PredictionError('CONTACT_ZERO_NOT_AVAILABLE_BEFORE_OBSERVATION')
                actual=data['axes'][0][3]
                if not limits[0]<=actual<=limits[1] or not limits[0]<=zero<=limits[1]:
                    raise PredictionError('DEPTH_OUTSIDE_CALIBRATION_RANGE')
                depth=(actual-zero)/scale
                if depth>origin+DEPTH_ATOL_MM: raise PredictionError('ORIGIN_NOT_OBSERVED')
                movement=dict(schema='PRED_R01_MOTION_V1',**{k:row[k] for k in ('processing_session_id','bridge_session','bridge_sequence')},
                    time_s=link['time_s'],time_domain=link['time_domain'],actual_depth_mm=depth,
                    alignment_verified=True,source=dict(control=dict(event_ref,record_sha256=digest(event)),link=dict(link_ref,record_sha256=digest(link)),
                        control_session_id=control_id,generation=gen,lower_sequence=sequence,
                        actual_count=actual,signed_counts_per_mm=scale,contact_zero_count=zero,
                        contact_zero=zero_ref,calibration_import=import_ref,calibration_sha256=cal_sha,
                        native_times={k:event.get(k) for k in ('utc','qt_arrival_steady_ns','lower_steady_ns_ms_resolution')},
                        alignment_prefix_sha256=session.config['evidence']['time_depth_alignment']['sha256']))
                if start_ref is not None: movement['source']['control_scope_start']=start_ref
                seen_inputs[key]=(content,movement)
            normalized=qt_observation(row,curv_ref,movement,dict(generated_sidecar_line=len(movements)+1))
            session.update(normalized)
            movements.append(movement); used_links.append(link)
            selected.append(dict(curvature=curv_ref,link=link_ref,control=movement['source']['control']))
            if abs(session.depth_mm-origin)<=DEPTH_ATOL_MM: break
        snapshot=session.freeze(origin)
        if digest(used_links)!=session.config['evidence']['time_depth_alignment']['sha256']:
            raise PredictionError('ALIGNMENT_PREFIX_EVIDENCE_MISMATCH',status='INVALID')
        if snapshot.speed_mm_s is None: raise PredictionError('VALID_CAUSAL_SPEED_UNAVAILABLE')
        if any(file_sha(p)!=sha for p,sha in sources.items()):
            raise PredictionError('INPUT_CHANGED_DURING_RUN',status='INVALID')
    except PredictionError as exc:
        exc.details=[*exc.details,dict(accepted_observations=len(session.input_indices),
            last_committed_depth_mm=session.depth_mm,accepted_prefix_sha256=session._prefix.hexdigest(),
            selected_sources=selected,audit=session.audit)]
        raise
    receipt=dict(schema='PRED_R02_ADAPTATION_V1',software_version=__version__,status='READY_FOR_REPLAY',frames=len(movements),
        origin_mm=snapshot.depth_mm,origin_state_sha256=snapshot.state_sha256,
        origin_covariance_sha256=snapshot.covariance_sha256,accepted_prefix_sha256=snapshot.accepted_prefix_sha256,
        alignment_prefix_sha256=digest(used_links),input_file_hashes=sources,selected_sources=selected,
        audit=session.audit,predictions=None,hardware_access=False,qt_integration=False,
        real_prediction_accuracy='NOT_VERIFIED',
        data_provenance=session.config['evidence'].get('classification','REAL_SOURCE_WITH_EXTERNAL_ACCEPTANCE_DECLARATIONS'),
        evidence_semantics='External acceptance declarations bound to source hashes; software does not certify physical calibration or clock alignment')
    if start_ref is not None: receipt['control_scope_start']=start_ref
    return receipt,movements
