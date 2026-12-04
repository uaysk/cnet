from hashlib import sha256
import json
from math import isfinite
import re


SCHEMA = 'cnet-forecast-v1'
ORIGINS = frozenset(('live','approved-replay','reconstructed'))
HASH = re.compile(r'[0-9a-f]{64}\Z')


def identifier(values):
    return sha256(json.dumps(values,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def digest(value):
    if not isinstance(value,str) or not HASH.fullmatch(value):
        raise ValueError('expected a SHA-256 identity')
    return value


def timestamp(value):
    if type(value) not in (float,int) or not isfinite(value) or value<=0:
        raise ValueError('expected positive UTC epoch seconds')
    return value


def quantity(value):
    if type(value) not in (float,int) or not isfinite(value) or value<0:
        raise ValueError('quantity must be finite and nonnegative')
    return value


def issue(*, stream, sequence, origin, observation, observation_available, issued, ingested,
          release, request, source, provenance, issue_clock):
    if (not re.fullmatch(r'[A-Za-z0-9._-]{1,96}',stream) or type(sequence) is not int or sequence<0
            or provenance not in ORIGINS or issue_clock not in ('observed','archived-compute-clock')):
        raise ValueError('invalid forecast stream, sequence or provenance')
    release,request,source = map(digest,(release,request,source))
    if type(origin) is not int:
        raise ValueError('origin must be a whole UTC second')
    origin,issued,ingested = map(timestamp,(origin,issued,ingested))
    if not origin<=issued<=ingested:
        raise ValueError('forecast issue or ingestion predates its input')
    if (observation is None)!=(observation_available is None):
        raise ValueError('observation and publication evidence must be provided together')
    if observation is not None:
        observation,observation_available = map(timestamp,(observation,observation_available))
        if not observation<=observation_available<=origin:
            raise ValueError('future observations cannot be used for forecasting')
    if provenance=='live' and (observation is None or issue_clock!='observed'):
        raise ValueError('live forecasts require witnessed issue and input availability times')
    identity = identifier([SCHEMA,stream,sequence,origin,release,request])
    return dict(schema=SCHEMA,inference_id=identity,trace_id=identifier(['trace',identity])[:32],
                stream_key=stream,sequence=sequence,origin_epoch=origin,observation_epoch=observation,
                observation_available_epoch=observation_available,issued_epoch=issued,ingested_epoch=ingested,
                model_release_id=release,request_sha256=request,source_sha256=source,provenance=provenance,
                issue_clock=issue_clock)


def cell(event, *, entity, scope, target, horizon_minutes, unit, quality, quantiles, score=None, alert=None):
    if (scope not in ('node','workload') or quality not in ('observed','zero','missing','unverified')
            or not entity or not target or not unit or type(horizon_minutes) is not int or horizon_minutes<=0):
        raise ValueError('invalid forecast cell axes')
    if quantiles is None:
        if quality!='missing':
            raise ValueError('supply forecast quantiles for an available cell')
        q50=raw=final=None
    else:
        q50,raw,final = map(quantity,quantiles)
        if final<q50:
            raise ValueError('calibrated Q90 is below Q50')
    if score is not None and (type(score) not in (float,int) or not isfinite(score)):
        raise ValueError('nonfinite scores are represented with null')
    if alert is not None and type(alert) is not bool:
        raise ValueError('alert must preserve the issued boolean decision')
    origin = event['origin_epoch']
    digest(event['inference_id'])
    return dict(inference_id=event['inference_id'],entity_id=entity,scope=scope,target_id=target,unit=unit,
                horizon_minutes=horizon_minutes,target_interval_start_epoch=origin,
                target_interval_end_epoch=origin+horizon_minutes*60,quality=quality,forecast_valid=quantiles is not None,
                q50=q50,q90_raw=raw,q90_final=final,score=score,alert=alert)


def actual(forecast, *, revision, as_of, available, ingested, value, valid, source, status):
    if (type(revision) is not int or revision<0 or type(valid) is not bool
            or status not in ('provisional','mature','missing') or (status=='missing')==valid):
        raise ValueError('invalid actual revision or validity state')
    as_of,available,ingested = map(timestamp,(as_of,available,ingested))
    if not available<=ingested<=as_of or (status=='mature' and available<forecast['target_interval_end_epoch']):
        raise ValueError('actual revision is unavailable or its target interval has not matured')
    if (value is None)==valid or (valid and not isfinite(quantity(value))):
        raise ValueError('actual validity must distinguish missing values from zero')
    return dict(inference_id=forecast['inference_id'],entity_id=forecast['entity_id'],target_id=forecast['target_id'],
                revision=revision,available_epoch=available,ingested_epoch=ingested,unit=forecast['unit'],
                status=status,valid=valid,value=value,source_sha256=digest(source))


def visible_actual(forecast, revisions, as_of):
    as_of = timestamp(as_of)
    keys = ('inference_id','entity_id','target_id')
    return max((row for row in revisions if row['available_epoch']<=as_of and row['ingested_epoch']<=as_of
                and all(row[name]==forecast[name] for name in keys)),
               key=lambda row:row['revision'],default=None)
