from dataclasses import dataclass
import copy, hashlib, json, math, time
import numpy as np
from . import __version__
from .config import canonical, digest, number, validate_config
from .core import load_core, verify_frozen
from .errors import PredictionError

DEPTH_ATOL_MM = 1e-9

def array_sha(a):
    a=np.asarray(a,dtype=np.float64,order='C')
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()

@dataclass(frozen=True)
class FrozenPosterior:
    config_json: str
    engine_config_json: str
    depth_mm: float
    time_s: float
    speed_mm_s: float | None
    speed_source: str
    dimension: int
    state_bytes: bytes
    covariance_bytes: bytes
    input_indices_json: str
    audit_json: str
    accepted_prefix_sha256: str

    @property
    def x(self): return np.frombuffer(self.state_bytes,dtype=np.float64)
    @property
    def P(self): return np.frombuffer(self.covariance_bytes,dtype=np.float64).reshape(self.dimension,self.dimension)
    @property
    def state_sha256(self): return array_sha(self.x)
    @property
    def covariance_sha256(self): return array_sha(self.P)

class PredictionSession:
    def __init__(self,config):
        self.config,self.engine_config=validate_config(config)
        self.engine=load_core().ActiveContactFilter(self.config['method'],self.engine_config)
        self.time_s=None; self.depth_mm=None; self.speed_mm_s=None
        self.speed_source='UNAVAILABLE'; self.seen={}; self.input_indices=[]; self.audit=[]
        self._prefix=hashlib.sha256(); self._terminal=None; self._last_sequence=None; self._last_array_index=None

    def _update(self,observation):
        if not isinstance(observation,dict) or observation.get('schema')!='PRED_R01_OBSERVATION_V1':
            raise PredictionError('OBSERVATION_SCHEMA',status='INVALID')
        o=copy.deepcopy(observation); identity=o.get('record_id')
        if not isinstance(identity,str) or not identity: raise PredictionError('RECORD_ID_REQUIRED',status='INVALID')
        identity_hash=digest(o.get('_identity_content',{k:v for k,v in o.items() if not k.startswith('_')}))
        if identity in self.seen:
            if self.seen[identity]!=identity_hash: raise PredictionError('CONFLICTING_DUPLICATE_ID',status='INVALID')
            self.audit.append(dict(event='EXACT_DUPLICATE_SKIPPED',record_id=identity,input=o.get('_input_ref')))
            return dict(status='DUPLICATE_SKIPPED',record_id=identity)
        # Missing physical fields stay null and produce a readiness failure.
        missing=[k for k in ('time_s','actual_depth_mm','curvature_per_m') if o.get(k) is None]
        if missing: raise PredictionError('MISSING_OBSERVATION_FIELDS',details=missing)
        if o.get('data_kind')!=self.config['data_kind']: raise PredictionError('DATA_KIND_MISMATCH',status='INVALID')
        if o.get('time_domain')!=self.config['time_domain']: raise PredictionError('TIME_DOMAIN_MISMATCH')
        if o.get('valid_for_model_observation') is not True:
            raise PredictionError('OBSERVATION_NOT_VALID_FOR_MODEL',details=o.get('validity_reasons',[]))
        if o.get('motion_status') in ('PAUSED','RETRACTING','ROTATING'):
            raise PredictionError('UNSUPPORTED_MOTION',details=[o['motion_status']])
        t=number(o['time_s'],'time_s'); d=number(o['actual_depth_mm'],'actual_depth_mm')
        ids=o.get('station_ids'); y=o['curvature_per_m']; expected=self.config['observation']['station_ids']
        if not isinstance(ids,list) or len(ids)!=3 or len(set(ids))!=3 or set(ids)!=set(expected):
            raise PredictionError('STATION_ID_MISMATCH',status='INVALID')
        if not isinstance(y,list) or len(y)!=3: raise PredictionError('THREE_CURVATURE_VALUES_REQUIRED',status='INVALID')
        if o.get('qt_interface') is not None:
            interface=self.config.get('qt_interface')
            if not isinstance(interface,dict) or any(not interface.get(k) for k in ('interface_config_sha256','matrix_file_sha256','geometry_version')):
                raise PredictionError('QT_INTERFACE_CONFIGURATION_REQUIRED')
            if any(interface[k]!=o['qt_interface'].get(k) for k in ('interface_config_sha256','matrix_file_sha256','geometry_version')):
                raise PredictionError('QT_INTERFACE_CONFIGURATION_MISMATCH',status='INVALID')
            gauges=o.get('effective_gauge_length_mm')
            if not isinstance(gauges,list) or len(gauges)!=3 or any(v is None for v in gauges):
                raise PredictionError('QT_EFFECTIVE_GAUGE_LENGTH_UNAVAILABLE')
            for v in gauges:
                if number(v,'effective_gauge_length_mm',positive=True)!=self.config['observation']['width_mm']:
                    raise PredictionError('QT_EFFECTIVE_GAUGE_LENGTH_MISMATCH',status='INVALID')
        values={k:number(v,'curvature_per_m') for k,v in zip(ids,y)}
        y=np.array([values[k] for k in expected])  # original H is already in 1/m
        if not isinstance(o.get('source'),dict) or not o['source']:
            raise PredictionError('ORIGINAL_SOURCE_INDEX_REQUIRED',status='INVALID')
        motion = o['source'].get('motion_origin') or {}
        m2_evidence = self.config.get('evidence', {}).get('m2_trial')
        if m2_evidence or o['source'].get('control_format') == 'M2' or motion.get('control_format') == 'M2':
            if not m2_evidence or m2_evidence.get('status') != 'INDEPENDENTLY_ACCEPTED':
                raise PredictionError('M2_TRIAL_EVIDENCE_REQUIRED')
            if (motion.get('control_format') != 'M2' or not motion.get('m2_trial_sha256')
                    or motion['m2_trial_sha256'] != m2_evidence.get('sha256')
                    or motion.get('alignment_prefix_sha256') != self.config['evidence']['time_depth_alignment']['sha256']):
                raise PredictionError('M2_MOTION_SIDECAR_EVIDENCE_MISMATCH', status='INVALID')
        e=max(0.,d-self.config['contact']['dc_mm'])
        if e>self.config['known']['physics']['L']: raise PredictionError('OUTSIDE_MODEL_DOMAIN')
        speed=self.config.get('synthetic_speed_mm_s') if self.config['data_kind']=='SYNTHETIC' else None
        if self.depth_mm is None:
            if d>self.config['contact']['dc_mm']: raise PredictionError('INITIAL_OBSERVATION_AFTER_CONTACT')
        else:
            dt=t-self.time_s; dd=d-self.depth_mm
            if dt<=0: raise PredictionError('NONINCREASING_TIME',status='INVALID')
            if dd==0: raise PredictionError('PAUSED_OR_NO_FORWARD_DEPTH')
            if dd<0: raise PredictionError('RETRACTION_NOT_SUPPORTED')
            gap=self.config['gap']
            if dd>gap['max_depth_mm']+1e-12 or dt>gap['max_time_s']+1e-12:
                raise PredictionError('GAP_LIMIT_EXCEEDED',details=[dict(delta_depth_mm=dd,delta_time_s=dt)])
            measured=dd/dt
            if speed is not None:
                if not math.isclose(measured,speed,rel_tol=1e-9,abs_tol=1e-12):
                    raise PredictionError('SYNTHETIC_TIME_SPEED_MISMATCH',status='INVALID')
            else: speed=number(measured,'derived_actual_speed_mm_s',positive=True)
            seq=o.get('sequence'); index=o.get('source',{}).get('index')
            seq_gap=self._last_sequence is not None and isinstance(seq,int) and not isinstance(seq,bool) and seq>self._last_sequence+1
            index_gap=self._last_array_index is not None and isinstance(index,int) and not isinstance(index,bool) and index>self._last_array_index+1
            if self._last_sequence is not None and seq is not None and (not isinstance(seq,int) or isinstance(seq,bool) or seq<=self._last_sequence):
                raise PredictionError('NONINCREASING_SOURCE_SEQUENCE',status='INVALID')
            if o.get('gap_detected') is True or seq_gap or index_gap:
                self.audit.append(dict(event='FINITE_GAP_PROPAGATED_WITHOUT_SYNTHETIC_OBSERVATIONS',record_id=identity,
                    delta_depth_mm=dd,delta_time_s=dt))
        if speed is not None: number(speed,'speed_mm_s',positive=True)
        # For the initial real observation, speed=None is intentionally unused
        # by frozen update(). Prediction stays unavailable until actual motion.
        try:
            self.engine.update(d,y,speed)
        except Exception as exc:
            raise PredictionError('FROZEN_CORE_UPDATE_FAILED',repr(exc),status='INVALID') from exc
        scale=max(1.,float(np.linalg.norm(self.engine.P,ord=np.inf)))
        if not np.isfinite(self.engine.x).all() or not np.isfinite(self.engine.P).all() or np.linalg.eigvalsh(self.engine.P).min()/scale < -1e-10:
            raise PredictionError('NUMERICAL_POSTERIOR_FAILURE',status='INVALID')
        self.time_s=t; self.depth_mm=d; self.speed_mm_s=speed
        self.speed_source='FROZEN_SYNTHETIC_PROTOCOL' if self.config['data_kind']=='SYNTHETIC' else ('CAUSAL_ACTUAL_DEPTH_TIME_INTERVAL' if speed is not None else 'UNAVAILABLE')
        self.seen[identity]=identity_hash; self._prefix.update(bytes.fromhex(identity_hash))
        self._last_sequence=o.get('sequence')
        self._last_array_index=o.get('source',{}).get('index')
        self.input_indices.append(dict(record_id=identity,depth_mm=d,time_s=t,source=o['source'],input=o.get('_input_ref')))
        stat=self.engine.stats[-1]
        if stat['bound_hits']:
            self.audit.append(dict(event='FROZEN_PARAMETER_BOUND_HIT',record_id=identity,parameters=stat['bound_parameters']))
        return dict(status='UPDATED',record_id=identity,depth_mm=d,state_dimension=self.engine.nx)

    def update(self,observation):
        if self._terminal is not None: raise PredictionError('SESSION_TERMINATED',details=[self._terminal])
        try: return self._update(observation)
        except PredictionError as exc:
            self._terminal=exc.as_dict(); raise
        except (TypeError,ValueError,KeyError) as exc:
            err=PredictionError('MALFORMED_OBSERVATION',str(exc),status='INVALID')
            self._terminal=err.as_dict(); raise err from exc

    def freeze(self,origin_mm):
        if self._terminal is not None: raise PredictionError('SESSION_TERMINATED',details=[self._terminal])
        origin=number(origin_mm,'origin_mm')
        if self.depth_mm is None or abs(self.depth_mm-origin)>DEPTH_ATOL_MM:
            raise PredictionError('ORIGIN_NOT_OBSERVED')
        return FrozenPosterior(canonical(self.config),canonical(self.engine_config),self.depth_mm,self.time_s,
            self.speed_mm_s,self.speed_source,self.engine.nx,self.engine.x.astype(np.float64).tobytes(),
            self.engine.P.astype(np.float64).tobytes(),canonical(self.input_indices),canonical(self.audit),self._prefix.hexdigest())

def m2_forecast_origin(snapshot, config=None, indices=None):
    """Apply C1 at the shared forecast boundary, including direct sidecar replay."""
    config = json.loads(snapshot.config_json) if config is None else config
    if not config.get('evidence', {}).get('m2_trial'):
        return {}
    indices = json.loads(snapshot.input_indices_json) if indices is None else indices
    motion = indices[-1]['source'].get('motion_origin', {})
    effective = snapshot.depth_mm-config['contact']['dc_mm']
    if effective <= 0:
        raise PredictionError('M2_FORECAST_REQUIRES_POST_CONTACT')
    trial = motion.get('trial_evidence')
    if trial is None:
        raise PredictionError('M2_TRIGGER_ORIGIN_MISMATCH')
    if digest(trial) != config['evidence']['m2_trial']['sha256']:
        raise PredictionError('M2_TRIAL_EVIDENCE_MISMATCH', status='INVALID')
    trigger = trial['trigger']
    threshold = number(trigger.get('planned_depth_mm'), 'planned_depth_mm', positive=True)
    if trigger.get('frame') != indices[-1]['source'].get('qt_frame_identity') or effective+DEPTH_ATOL_MM < threshold:
        raise PredictionError('M2_TRIGGER_ORIGIN_MISMATCH')
    return dict(control_format='M2', trial_id=trial['trial_id'], planned_depth_mm=threshold,
                origin_effective_depth_mm=effective, trigger_steady_ns=trigger['qt_steady_ns'],
                research_prediction_status='NOT_READY_C2_FUTURE_SPEED_CONTRACT',
                forecast_usage='OFFLINE_DIAGNOSTIC_ONLY')


def _m2_future_condition(plan, config, motion):
    if not isinstance(plan, dict) or plan.get('schema') != 'PRED_M2_FUTURE_PLAN_V1':
        raise PredictionError('M2_FUTURE_PLAN_SCHEMA_REQUIRED', status='INVALID')
    accepted = config['evidence'].get('m2_future_plan')
    if not isinstance(accepted, dict) or accepted.get('status') != 'INDEPENDENTLY_ACCEPTED':
        raise PredictionError('M2_FUTURE_PLAN_EVIDENCE_REQUIRED')
    try:
        plan_sha = digest(plan)
    except (ValueError, TypeError) as exc:
        raise PredictionError('M2_FUTURE_PLAN_SCHEMA_REQUIRED', status='INVALID') from exc
    if plan_sha != accepted.get('sha256'):
        raise PredictionError('M2_FUTURE_PLAN_EVIDENCE_MISMATCH', status='INVALID')
    proof = motion.get('future_plan_evidence')
    if not proof:
        raise PredictionError('M2_PRETRIGGER_DECLARATION_REQUIRED')
    intent = proof['intent_record']
    declaration = proof['declaration']
    original = declaration['record']
    if (plan.get('m2_trial_sha256') != motion['m2_trial_sha256']
            or plan.get('declaration') != declaration['ref']
            or digest(original) != declaration['ref']['record_sha256']
            or digest(intent) != motion['forward_intent']['record_sha256']
            or original.get('event') != 'M2_FUTURE_SPEED_DECLARED'
            or original.get('move_id') != intent.get('id') or intent.get('id') != motion['move_id']
            or any(original.get(k) != v for k, v in motion['scope'].items())):
        raise PredictionError('M2_FUTURE_PLAN_SOURCE_CONFLICT', status='INVALID')
    declared = original.get('declared_steady_ns')
    trigger = motion['trial_evidence']['trigger']
    if (not isinstance(declared, str) or not declared.isascii() or not declared.isdecimal()
            or original.get('qt_clock_id') != trigger['qt_clock_id']
            or int(declared) >= int(trigger['qt_steady_ns'])):
        raise PredictionError('M2_FUTURE_PLAN_NOT_PREDECLARED', status='INVALID')
    if intent.get('feed_mm_s') is None:
        raise PredictionError('M2_FUTURE_SPEED_UNAVAILABLE')
    speed = number(intent['feed_mm_s'], 'motion_intent.feed_mm_s', positive=True)
    if ('planned_speed_mm_s' in plan
            and number(plan['planned_speed_mm_s'], 'planned_speed_mm_s', positive=True) != speed):
        raise PredictionError('M2_FUTURE_SPEED_CONFLICT', status='INVALID')
    interval = original.get('constant_speed_range_mm')
    if interval is None:
        raise PredictionError('M2_CONSTANT_SPEED_RANGE_REQUIRED')
    if not isinstance(interval, list) or len(interval) != 2:
        raise PredictionError('M2_CONSTANT_SPEED_RANGE_INVALID', status='INVALID')
    start, end = (number(v, 'constant_speed_range_mm', nonnegative=True) for v in interval)
    target = proof['segment_target_count']
    if type(target) is not int:
        raise PredictionError('M2_SEGMENT_TARGET_UNAVAILABLE')
    segment_end = (target-motion['contact_zero_count'])/motion['signed_counts_per_mm']
    if not start < end or end > segment_end+DEPTH_ATOL_MM:
        raise PredictionError('M2_CONSTANT_SPEED_RANGE_INVALID', status='INVALID')
    return dict(planned_speed_mm_s=speed, future_constant_speed_range_mm=[start, end],
                segment_end_effective_depth_mm=segment_end,
                future_plan_sha256=plan_sha, future_plan_declared_steady_ns=declared,
                future_plan_declaration=declaration['ref'], future_speed_motion_intent=motion['forward_intent'],
                actual_future_speed_status='PENDING_POST_TRIAL_VERIFICATION')


def predict(snapshot,horizons_mm=(5.,10.,20.), *, future_plan=None):
    if not isinstance(snapshot,FrozenPosterior): raise PredictionError('FROZEN_POSTERIOR_REQUIRED',status='INVALID')
    if not isinstance(horizons_mm,(tuple,list)) or not horizons_mm: raise PredictionError('HORIZONS_REQUIRED',status='INVALID')
    c=json.loads(snapshot.config_json); corecfg=json.loads(snapshot.engine_config_json)
    indices = json.loads(snapshot.input_indices_json)
    m2_origin = m2_forecast_origin(snapshot, c, indices)
    if future_plan is not None and not m2_origin:
        raise PredictionError('M2_FUTURE_PLAN_REQUIRES_M2_ORIGIN', status='INVALID')
    future_speed, speed_source = snapshot.speed_mm_s, snapshot.speed_source
    condition = {}
    if m2_origin:
        m2_origin.update(history_speed_mm_s=snapshot.speed_mm_s, history_speed_source=snapshot.speed_source,
                         data_provenance=c['evidence'].get('classification', 'M2_SOURCE_WITH_EXTERNAL_ACCEPTANCE'))
        if future_plan is not None:
            condition = _m2_future_condition(future_plan, c, indices[-1]['source']['motion_origin'])
            future_speed = condition['planned_speed_mm_s']
            speed_source = 'PREDECLARED_M2_MOTION_INTENT'
            m2_origin.update(condition, forecast_usage='OFFLINE_CONDITIONAL_ONLY',
                             research_prediction_status='NOT_READY_E2_PHYSICAL_VALIDATION')
    # Verification and reconstruction isolate all core caches as well as x/P.
    manifest=verify_frozen(); before=(snapshot.state_sha256,snapshot.covariance_sha256)
    base=load_core().ActiveContactFilter(c['method'],corecfg)
    current_tip=float(base.beam.tip@snapshot.x[:3]); rows=[]
    for raw in horizons_mm:
        started=time.perf_counter(); safe_horizon=raw if isinstance(raw,(int,float)) and not isinstance(raw,bool) and math.isfinite(raw) else None
        row=dict(horizon_mm=safe_horizon,predicted_tip_y_mm=None,delta_tip_y_mm=None,
            predicted_q=None,conditional_q_covariance=None,conditional_tip_variance_mm2=None,conditional_tip_sd_mm=None)
        try:
            h=number(raw,'horizon_mm',positive=True)
            if h not in (5.,10.,20.): raise PredictionError('UNSUPPORTED_HORIZON',status='INVALID')
            target=snapshot.depth_mm+h; row['target_depth_mm']=target
            if m2_origin:
                row['target_effective_depth_mm'] = m2_origin['origin_effective_depth_mm']+h
            if future_speed is None: raise PredictionError('VALID_CAUSAL_SPEED_UNAVAILABLE')
            number(future_speed,'future_speed_mm_s',positive=True)
            if max(0.,target-c['contact']['dc_mm'])>c['known']['physics']['L']:
                raise PredictionError('OUTSIDE_MODEL_DOMAIN')
            if target>c['D_task_mm']: raise PredictionError('OUTSIDE_TASK_DOMAIN')
            if condition:
                start, end = condition['future_constant_speed_range_mm']
                inside = (start-DEPTH_ATOL_MM <= m2_origin['origin_effective_depth_mm']
                          and row['target_effective_depth_mm'] <= end+DEPTH_ATOL_MM)
                if not inside:
                    raise PredictionError('OUTSIDE_FUTURE_CONSTANT_SPEED_RANGE')
                row['nominal_prediction_dt_s'] = h/future_speed
            f=load_core().ActiveContactFilter(c['method'],copy.deepcopy(corecfg))
            f.x=snapshot.x.copy(); f.P=snapshot.P.copy(); f.depth=snapshot.depth_mm
            q,Q=f.forecast(h,future_speed)
            scale=max(1.,float(np.linalg.norm(Q,ord=np.inf)))
            if not np.isfinite(q).all() or not np.isfinite(Q).all() or np.linalg.eigvalsh((Q+Q.T)/2).min()/scale < -1e-10:
                raise PredictionError('NUMERICAL_FORECAST_FAILURE',status='INVALID')
            if array_sha(f.x)!=before[0] or array_sha(f.P)!=before[1]:
                raise PredictionError('CORE_MODIFIED_ORIGIN_POSTERIOR',status='INVALID')
            tip=float(f.beam.tip@q); variance=float(f.beam.tip@Q@f.beam.tip)
            if variance < -1e-10: raise PredictionError('NEGATIVE_TIP_VARIANCE',status='INVALID')
            row.update(status='PREDICTED',code='OK',predicted_tip_y_mm=tip,delta_tip_y_mm=tip-current_tip,
                predicted_q=q.tolist(),conditional_q_covariance=Q.tolist(),conditional_tip_variance_mm2=max(variance,0.),
                conditional_tip_sd_mm=float(np.sqrt(max(variance,0.))),model_domain=True,task_domain=True,
                within_declared_reference_range=None if c.get('D_valid_mm') is None else target<=c['D_valid_mm'],
                scoring_status='NOT_SCORED_NO_TRUTH_INPUT')
        except PredictionError as exc: row.update(exc.as_dict())
        except Exception as exc: row.update(status='INVALID',code='FROZEN_CORE_FORECAST_FAILED',message=repr(exc))
        if m2_origin:
            row['c2_condition_met'] = bool(condition) and row['status']=='PREDICTED'
        row['compute_ms']=(time.perf_counter()-started)*1000; rows.append(row)
    after=(snapshot.state_sha256,snapshot.covariance_sha256)
    if before!=after: raise PredictionError('SNAPSHOT_MUTATED',status='INVALID')
    successes=sum(r['status']=='PREDICTED' for r in rows)
    status='PREDICTED' if successes==len(rows) else 'PARTIAL' if successes else ('INVALID' if any(r['status']=='INVALID' for r in rows) else 'NOT_READY')
    return dict(schema='PRED_R01_RECEIPT_V1',software_version=__version__,status=status,data_kind=c['data_kind'],method=c['method'],
        origin_mm=snapshot.depth_mm,origin_time_s=snapshot.time_s,current_tip_y_mm=current_tip,
        future_speed_mm_s=future_speed,speed_source=speed_source,future_speed_condition='CONSTANT_OVER_EACH_FORECAST_WINDOW',
        config_sha256=digest(c),core_config_sha256=digest(corecfg),model_archive_sha256=manifest['sim_c_archive_sha256'],
        core_source_hashes=manifest['files'],state_dimension=snapshot.dimension,
        origin_state_sha256=before[0],origin_covariance_sha256=before[1],origin_unchanged=before==after,
        accepted_prefix_sha256=snapshot.accepted_prefix_sha256,input_indices=indices,**m2_origin,
        audit=json.loads(snapshot.audit_json),contact=c['contact'],observation_geometry=c['observation'],
        physical_evidence=c.get('evidence',{}),model_parameters=c['known'],prior=c['prior'],assumptions=c['assumptions'],
        D_task_mm=c['D_task_mm'],D_valid_mm=c.get('D_valid_mm'),predictions=rows,
        uncertainty_label='MODEL_CONDITIONAL_COVARIANCE_NOT_CALIBRATED_REAL_PREDICTION_ACCURACY',
        delta_uncertainty='NOT_REPORTED: future marginal covariance is not displacement-difference covariance',
        hardware_access=False,qt_integration=False)
