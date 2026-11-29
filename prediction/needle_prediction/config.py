import copy, hashlib, json, math
from .errors import PredictionError
from .core import load_core

METHODS = ('STATE_ONLY','K_ONLY','P_ONLY','KP_JOINT')
REAL_EVIDENCE = ('depth_calibration','curvature_calibration','geometry','contact_zero',
                 'physics','time_depth_alignment','plane_registration')

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)

def digest(value): return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()

def number(value, field, *, positive=False, nonnegative=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise PredictionError('INVALID_NUMBER', field, status='INVALID')
    if positive and value<=0 or nonnegative and value<0:
        raise PredictionError('INVALID_NUMBER_RANGE', field, status='INVALID')
    return float(value)

def required(obj, key, field):
    if not isinstance(obj,dict) or key not in obj or obj[key] is None:
        raise PredictionError('MISSING_CONFIGURATION', field)
    return obj[key]

def validate_config(config):
    if not isinstance(config,dict) or config.get('schema')!='PRED_R01_CONFIG_V1':
        raise PredictionError('CONFIG_SCHEMA', status='INVALID')
    c = copy.deepcopy(config)
    kind = c.get('data_kind')
    if kind not in ('SYNTHETIC','REAL'): raise PredictionError('DATA_KIND_REQUIRED', status='INVALID')
    if c.get('method','KP_JOINT') not in METHODS: raise PredictionError('UNSUPPORTED_METHOD',status='INVALID')
    c.setdefault('method','KP_JOINT')
    known=required(c,'known','known'); ph=required(known,'physics','known.physics')
    for key in ('L','EI','C','density_kg_m3','diameter_mm'):
        v=required(ph,key,'known.physics.'+key)
        number(v,key,positive=key!='C',nonnegative=key=='C')
    number(required(known,'noise_sigma_per_m','noise_sigma_per_m'),'noise_sigma_per_m',positive=True)
    prior=required(c,'prior','prior')
    for k in ('K0','P0'): number(required(prior,k,'prior.'+k),k,positive=True)
    if not 3e-5<=prior['K0']<=.5 or not .0005<=prior['P0']<=.05:
        raise PredictionError('PRIOR_OUTSIDE_FROZEN_BOUNDS',status='INVALID')
    contact=required(c,'contact','contact')
    if contact.get('kind') not in ('LINEAR','SMOOTHSTEP') or contact.get('load_time')!='right':
        raise PredictionError('UNSUPPORTED_CONTACT_CONFIGURATION',status='INVALID')
    number(required(contact,'dc_mm','contact.dc_mm'),'dc_mm')
    number(required(contact,'ell_mm','contact.ell_mm'),'ell_mm',positive=True)
    ob=required(c,'observation','observation'); ids=ob.get('station_ids'); r=ob.get('r_tip_mm')
    if not isinstance(ids,list) or len(ids)!=3 or any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=3:
        raise PredictionError('THREE_UNIQUE_STATION_IDS_REQUIRED',status='INVALID')
    if not isinstance(r,list) or len(r)!=3: raise PredictionError('THREE_STATION_GEOMETRY_REQUIRED')
    w=required(ob,'width_mm','observation.width_mm')
    if isinstance(w,list): raise PredictionError('UNSUPPORTED_HETEROGENEOUS_GAUGE_LENGTH')
    number(w,'width_mm',positive=True)
    for pos in r:
        number(pos,'r_tip_mm',positive=True)
        if pos-w/2<0 or pos+w/2>ph['L']: raise PredictionError('GRATING_OUTSIDE_BEAM',status='INVALID')
    if len(set(r))!=3: raise PredictionError('DUPLICATE_STATION_GEOMETRY',status='INVALID')
    for k in ('max_depth_mm','max_time_s'):
        number(required(c.get('gap'),k,'gap.'+k),'gap.'+k,positive=True)
    number(required(c,'D_task_mm','D_task_mm'),'D_task_mm')
    if c['D_task_mm']<contact['dc_mm']: raise PredictionError('TASK_END_BEFORE_CONTACT',status='INVALID')
    if c.get('D_valid_mm') is not None: number(c['D_valid_mm'],'D_valid_mm')
    if not isinstance(c.get('time_domain'),str) or not c['time_domain']:
        raise PredictionError('TIME_DOMAIN_REQUIRED')
    assumptions=c.get('assumptions',{})
    expected=dict(planar=True,active_rotation=False,forward_only=True,constant_future_speed=True)
    if any(type(assumptions.get(k)) is not bool or assumptions[k]!=v for k,v in expected.items()):
        raise PredictionError('MODEL_ASSUMPTIONS_NOT_DECLARED_OR_UNSUPPORTED')
    if kind=='SYNTHETIC':
        number(required(c,'synthetic_speed_mm_s','synthetic_speed_mm_s'),'synthetic_speed_mm_s',positive=True)
    else:
        missing=[]
        for key in REAL_EVIDENCE:
            item=c.get('evidence',{}).get(key,{})
            s=item.get('sha256','') if isinstance(item,dict) else ''
            if not isinstance(item,dict) or item.get('status')!='INDEPENDENTLY_ACCEPTED' or not isinstance(s,str) or len(s)!=64 or any(x not in '0123456789abcdef' for x in s):
                missing.append(key)
        if missing: raise PredictionError('REAL_INPUT_NOT_VERIFIED',details=missing)
    # Assemble parameters using the ORIGINAL constructor. Never import a case's
    # hidden K/P, truth class, FE data or reference trajectory into the estimator.
    core=load_core()
    engine_cfg=core.independent_config(known,prior,contact,step=.25,memory=2.5)
    engine_cfg['observation']['r_tip_mm']=list(r)
    engine_cfg['observation']['width_mm']=w
    return c,engine_cfg
