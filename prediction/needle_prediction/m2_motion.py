"""Adapt native TENG journal records without translating them to NST1."""
from contextlib import closing
from pathlib import Path

from . import __version__
from .config import digest, number
from .core import file_sha
from .errors import PredictionError
from .io import frame_key, jsonl, qt_observation, read_json
from .qt_motion import _calibration, control_files, control_rows
from .session import DEPTH_ATOL_MM, PredictionSession, m2_forecast_origin

ORIGIN_EVENT = 'experiment_origin_recorded_no_motion'
BIND_EVENT = 'FBG_CONTROL_BIND'
FUTURE_CONDITION_EVENT = 'M2_FUTURE_SPEED_DECLARED'
BOUNDARY_EVENTS = ('EXPERIMENT_RECORD_ENDED', 'FBG_CONTROL_END')
SCOPE_KEYS = ('control_session_id', 'platform_session_id', 'experiment_id', 'processing_session_id')
FEEDBACK_KEYS = ('feedback_ref', 'connection_epoch', 'qt_clock_id', 'feedback_received_steady_ns')


def _require(condition, code, *, invalid=False, ref=None):
    if not condition:
        raise PredictionError(code, status='INVALID' if invalid else 'NOT_READY',
                              details=[] if ref is None else [ref])


def _decimal(value, field):
    _require(isinstance(value, str) and value.isascii() and value.isdecimal(),
             'M2_NATIVE_INTEGER_REQUIRED', ref=field)
    return int(value)


def _position(ref):
    name, line = ref.get('file_name'), ref.get('line')
    _require(isinstance(name, str) and type(line) is int and line > 0,
             'M2_ORIGINAL_CONTROL_REFERENCE_REQUIRED', ref=ref)
    return name, line


def _match_record(event, source, ref, kind):
    _require(event.get('event') == kind and ref.get('record_sha256') == digest(event),
             'M2_CONTROL_REFERENCE_MISMATCH', invalid=True, ref=source)


def _match_feedback(snapshot, event, count_field, ref):
    for field in (*FEEDBACK_KEYS, 'lower_device_ns', count_field):
        _require(snapshot.get(field) is not None, 'M2_FEEDBACK_EVIDENCE_MISSING', ref=field)
    _require(snapshot.get('feedback_valid') is True, 'M2_FEEDBACK_NOT_VALID', ref=ref)
    _require(event.get('wkc') == 6 and type(event.get('count0')) is int and
             all(isinstance(event.get(k), str) and event[k] for k in FEEDBACK_KEYS),
             'M2_FEEDBACK_NOT_VALID', ref=ref)
    _require(all(snapshot[k] == event.get(k) for k in FEEDBACK_KEYS)
             and snapshot['lower_device_ns'] == event.get('device_ns')
             and snapshot[count_field] == event.get('count0'),
             'M2_FEEDBACK_SOURCE_CONFLICT', invalid=True, ref=ref)


def adapt_m2(curvature_path, control_path, alignment_path, calibration_path, config,
             origin_mm, *, control_start, trial_path):
    origin = number(origin_mm, 'origin_mm')
    _require(Path(curvature_path).is_file(), 'M2_SAME_TRIAL_FBG_REQUIRED')
    _require(control_start is not None, 'M2_CONTROL_START_REQUIRED')
    session = PredictionSession(config)
    c = session.config
    _require(c['data_kind'] == 'REAL' and c['contact']['dc_mm'] == 0,
             'M2_REQUIRES_CONTACT_RELATIVE_CONFIGURATION', invalid=True)
    trial = read_json(trial_path)
    trial_sha = file_sha(trial_path)
    accepted = c['evidence'].get('m2_trial', {})
    _require(accepted.get('status') == 'INDEPENDENTLY_ACCEPTED', 'M2_TRIAL_EVIDENCE_REQUIRED')
    trial_digest = digest(trial)
    _require(trial_digest == accepted.get('sha256'), 'M2_TRIAL_EVIDENCE_MISMATCH', invalid=True)
    _require(trial.get('schema') == 'PRED_M2_TRIAL_V1' and bool(trial.get('trial_id')),
             'M2_TRIAL_SCHEMA_REQUIRED', invalid=True)
    scale, limits, cal_sha, sources = _calibration(calibration_path, c)
    trigger = trial['trigger']
    cutoff = _decimal(trigger.get('qt_steady_ns'), 'trigger.qt_steady_ns')
    threshold = number(trigger.get('planned_depth_mm'), 'planned_depth_mm', positive=True)
    zero_ref, zero_feedback_ref, intent_ref = (trial[k] for k in ('contact_zero', 'contact_feedback', 'forward_intent'))
    zero_pos, zero_feedback_pos, intent_pos = map(_position, (zero_ref, zero_feedback_ref, intent_ref))
    _require(zero_feedback_pos < zero_pos < intent_pos, 'M2_CONTACT_AND_FORWARD_ORDER', invalid=True)
    first = min(control_start, zero_feedback_pos)
    files = control_files(control_path)
    names = [p.name for p in files]
    _require(first[0] in names and control_start[0] in names and control_start[1] > 0,
             'CONTROL_START_NOT_FOUND', invalid=True)
    files = files[names.index(first[0]):]
    sources.update({str(p): file_sha(p) for p in (Path(curvature_path), Path(alignment_path), *files)})
    sources[str(trial_path)] = trial_sha
    binding = zero = zero_feedback = intent = declaration = previous = last_motion = None
    forward = False
    scope = None
    prior_seq = None
    movements, used_links, selected = [], [], []
    alignment_sha = c['evidence']['time_depth_alignment']['sha256']
    with (closing(control_rows(files, first[1])) as stream,
          closing(jsonl(alignment_path)) as links, closing(jsonl(curvature_path)) as curves):
        for row, curv_ref in curves:
            _require(row.get('schema') == 'T5_FBG_CURVATURE_V1', 'QT_CURVATURE_SCHEMA_REQUIRED', invalid=True)
            pair = next(links, None)
            _require(pair is not None, 'FRAME_LINK_MISSING', ref=curv_ref)
            link, link_ref = pair
            _require(link.get('schema') == 'PRED_M2_FRAME_LINK_V1' and frame_key(row) == frame_key(link),
                     'FRAME_LINK_IDENTITY_MISMATCH', invalid=True, ref=link_ref)
            _require(link.get('curvature_record_sha256') == digest(row), 'M2_CURVATURE_REFERENCE_MISMATCH',
                     invalid=True, ref=curv_ref)
            _require(link.get('time_domain') == c['time_domain'], 'TIME_DOMAIN_MISMATCH', ref=link_ref)
            target = _position(link['control'])
            _require(target > control_start and (previous is None or target > previous),
                     'M2_FEEDBACK_REFERENCE_NOT_FORWARD', invalid=True, ref=link_ref)
            for event, ref in stream:
                pos = _position(ref)
                _require(pos <= target, 'CONTROL_REFERENCE_NOT_FOUND', ref=link_ref)
                kind = event.get('event')
                seq = _decimal(event.get('audit_sequence'), 'audit_sequence')
                # The counter is sampled at writer time, so it cannot identify which
                # queued record was lost. A gap here leaves this used scope unproven.
                _require(prior_seq is None or seq == prior_seq+1, 'M2_CONTROL_COVERAGE_UNPROVEN', ref=ref)
                prior_seq = seq
                if pos == control_start:
                    _match_record(event, ref, {'record_sha256': trial.get('binding_sha256')}, BIND_EVENT)
                    binding = dict(ref, record_sha256=digest(event))
                    scope = {k: event.get(k) for k in SCOPE_KEYS}
                    _require(all(isinstance(v, str) and v for v in scope.values()), 'M2_BINDING_IDENTITY_MISSING')
                else:
                    _require(kind not in (BIND_EVENT, *BOUNDARY_EVENTS), 'CONTROL_SCOPE_CHANGED', ref=ref)
                    if binding is None:
                        _require(not event.get('processing_session_id'), 'CONTROL_SCOPE_CHANGED', ref=ref)
                if binding is not None:
                    _require(all(event.get(k) == v for k, v in scope.items()), 'CONTROL_SCOPE_CHANGED', ref=ref)
                if pos == zero_feedback_pos:
                    _match_record(event, ref, zero_feedback_ref, 'TENG_RX')
                    zero_feedback = event
                if zero_feedback is not None:
                    for key in ('control_session_id', 'platform_session_id', 'connection_epoch', 'qt_clock_id'):
                        if key == 'control_session_id' or event.get(key) is not None:
                            _require(event.get(key) == zero_feedback.get(key), 'CONTROL_SCOPE_CHANGED', ref=ref)
                if kind == ORIGIN_EVENT or pos == zero_pos:
                    _require(pos == zero_pos, 'CONTACT_ZERO_CHANGED', ref=ref)
                    _match_record(event, ref, zero_ref, ORIGIN_EVENT)
                    _require(c['evidence']['contact_zero']['sha256'] == digest(event),
                             'CONTACT_ZERO_EVIDENCE_MISMATCH', invalid=True, ref=ref)
                    _match_feedback(event, zero_feedback, 'origin_feed_count', ref)
                    _require(type(event.get('origin_feed_count')) is int and
                             event.get('feed_count') == event['origin_feed_count'],
                             'M2_CONTACT_COUNT_MISMATCH', invalid=True, ref=ref)
                    _require(_decimal(event.get('recorded_steady_ns'), 'contact.recorded_steady_ns') >=
                             _decimal(zero_feedback.get('feedback_received_steady_ns'), 'contact feedback arrival'),
                             'M2_CONTACT_FEEDBACK_NOT_AVAILABLE', ref=ref)
                    _require(bool(event.get('origin_id')) and event.get('feed_direction_count_sign') == (1 if scale > 0 else -1),
                             'M2_CONTACT_CALIBRATION_DIRECTION_MISMATCH', invalid=True, ref=ref)
                    zero = event
                if pos == intent_pos:
                    _match_record(event, ref, intent_ref, 'motion_intent')
                    _require(event.get('op') in (3, 10) and type(event.get('id')) is int,
                             'M2_FORWARD_INTENT_REQUIRED', ref=ref)
                    intent = event
                if (binding is not None and intent is not None and kind == FUTURE_CONDITION_EVENT
                        and event.get('move_id') == intent['id']):
                    declaration = dict(ref=dict(file_name=pos[0], line=pos[1], record_sha256=digest(event)),
                                       record=event)
                if intent is not None and kind == 'TENG_RX':
                    valid_segment = (event.get('move_id') == intent['id'] and event.get('phase') == 4
                                     and event.get('reason') == 0 and event.get('enabled') is True
                                     and event.get('wkc') == 6 and type(event.get('count0')) is int)
                    if valid_segment:
                        depth = (event['count0']-zero['origin_feed_count'])/scale
                        device_time = _decimal(event.get('device_ns'), 'device_ns')
                        if last_motion is not None:
                            _require(device_time >= last_motion[0] and depth >= last_motion[1]
                                     and (device_time > last_motion[0] or depth == last_motion[1]),
                                     'M2_FORWARD_FEEDBACK_DISCONTINUITY', ref=ref)
                            forward = forward or depth > last_motion[1]
                        last_motion = device_time, depth
                    else:
                        _require(last_motion is None, 'M2_FORWARD_SEGMENT_ENDED', ref=ref)
                else:
                    valid_segment = False
                if pos == target:
                    break
            else:
                raise PredictionError('CONTROL_REFERENCE_NOT_FOUND', details=[link_ref])
            _match_record(event, ref, link['control'], 'TENG_RX')
            _require(binding is not None and scope['platform_session_id'] == zero_feedback.get('platform_session_id')
                     and all(row.get(k) == scope[k] for k in SCOPE_KEYS[1:]),
                     'M2_CURVATURE_TRIAL_MISMATCH', invalid=True, ref=curv_ref)
            _require(forward and valid_segment, 'M2_FORWARD_FEEDBACK_REQUIRED', ref=ref)
            motion = row.get('motion_feedback_reference') or {}
            _match_feedback(motion, event, 'insertion_actual_count', ref)
            _require(motion.get('origin_id') == zero['origin_id'] and motion.get('origin_feed_count') == zero['origin_feed_count']
                     and all(motion.get(k) == scope[k] for k in SCOPE_KEYS[:2]),
                     'M2_FRAME_ORIGIN_OR_SCOPE_CONFLICT', invalid=True, ref=curv_ref)
            _require(motion.get('origin_valid') is True, 'M2_FRAME_ORIGIN_NOT_VALID', ref=curv_ref)
            received = _decimal(event.get('feedback_received_steady_ns'), 'feedback_received_steady_ns')
            available = _decimal(row.get('qt_available_steady_ns'), 'qt_available_steady_ns')
            _require(trigger.get('qt_clock_id') == event.get('qt_clock_id') == row.get('qt_clock_id'),
                     'M2_AVAILABILITY_CLOCK_MISMATCH', invalid=True, ref=curv_ref)
            _require(received <= available <= cutoff, 'M2_OBSERVATION_UNAVAILABLE_AT_TRIGGER', ref=curv_ref)
            _require(limits[0] <= event['count0'] <= limits[1] and limits[0] <= zero['origin_feed_count'] <= limits[1],
                     'DEPTH_OUTSIDE_CALIBRATION_RANGE', ref=ref)
            depth = last_motion[1]
            _require(depth <= origin+DEPTH_ATOL_MM, 'ORIGIN_NOT_OBSERVED', ref=curv_ref)
            if movements:
                _require(last_motion[0] > int(movements[-1]['source']['native_times']['device_ns']),
                         'M2_NONINCREASING_DEVICE_TIME', ref=ref)
            origin_frame = list(frame_key(row)) == trigger.get('frame')
            _require(origin_frame == (abs(depth-origin) <= DEPTH_ATOL_MM),
                     'M2_TRIGGER_ORIGIN_MISMATCH', ref=curv_ref)
            source = dict(control=dict(ref, record_sha256=digest(event)), link=dict(link_ref, record_sha256=digest(link)),
                          control_format='M2', trial_id=trial['trial_id'], m2_trial_sha256=trial_digest,
                          control_scope_start=binding, contact_zero=zero_ref, contact_feedback=zero_feedback_ref,
                          forward_intent=intent_ref, move_id=intent['id'], calibration_sha256=cal_sha,
                          scope=scope, actual_count=event['count0'], contact_zero_count=zero['origin_feed_count'],
                          signed_counts_per_mm=scale, origin_id=zero['origin_id'], feedback_ref=event['feedback_ref'],
                          connection_epoch=event['connection_epoch'], qt_clock_id=event['qt_clock_id'],
                          native_times={k: event.get(k) for k in ('device_ns', 'feedback_received_steady_ns', 'utc')},
                          qt_available_steady_ns=row['qt_available_steady_ns'], alignment_prefix_sha256=alignment_sha)
            if origin_frame:
                _require(depth+DEPTH_ATOL_MM >= threshold, 'M2_TRIGGER_ORIGIN_MISMATCH', ref=curv_ref)
                source['trial_evidence'] = trial
                if declaration is not None:
                    source['future_plan_evidence'] = dict(intent_record=intent, declaration=declaration,
                                                          segment_target_count=event.get('target0'))
            movement = dict(schema='PRED_R01_MOTION_V1',
                            **{k: row[k] for k in ('processing_session_id', 'bridge_session', 'bridge_sequence')},
                            time_s=number(link.get('time_s'), 'aligned time_s'), time_domain=link['time_domain'],
                            actual_depth_mm=depth, alignment_verified=True, source=source)
            session.update(qt_observation(row, curv_ref, movement, dict(generated_sidecar_line=len(movements)+1)))
            previous = target
            movements.append(movement)
            used_links.append(link)
            selected.append(dict(curvature=curv_ref, link=link_ref, control=source['control']))
            if origin_frame:
                break
    snapshot = session.freeze(origin)
    origin_metadata = m2_forecast_origin(snapshot)
    _require(digest(used_links) == alignment_sha, 'ALIGNMENT_PREFIX_EVIDENCE_MISMATCH', invalid=True)
    _require(snapshot.speed_mm_s is not None, 'VALID_CAUSAL_SPEED_UNAVAILABLE')
    _require(all(file_sha(p) == sha for p, sha in sources.items()), 'INPUT_CHANGED_DURING_RUN', invalid=True)
    return dict(schema='PRED_R02_ADAPTATION_V1', software_version=__version__, status='READY_FOR_REPLAY',
                frames=len(movements), origin_mm=snapshot.depth_mm, **origin_metadata,
                origin_state_sha256=snapshot.state_sha256, origin_covariance_sha256=snapshot.covariance_sha256,
                accepted_prefix_sha256=snapshot.accepted_prefix_sha256, alignment_prefix_sha256=alignment_sha,
                input_file_hashes=sources, selected_sources=selected, control_scope_start=binding,
                audit=session.audit, predictions=None, hardware_access=False, qt_integration=False,
                data_provenance=c['evidence'].get('classification', 'M2_SOURCE_WITH_EXTERNAL_ACCEPTANCE'),
                real_prediction_accuracy='NOT_VERIFIED'), movements
