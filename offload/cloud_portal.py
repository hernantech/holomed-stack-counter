"""Cloud compressed-video FeedViews and bounded upstream command controller."""
import collections
import functools
import copy
import threading
import time
import uuid

from . import protocol as P
from . import viewer_rendition as VR

ALIASES = {'cam102':'ptz5x','cam129':'ptz20x'}
AUTOFOCUS_S = 1.5                                    # circle mode: results this long after the camera settled are not trusted


def canonical(feed): return ALIASES.get(feed,feed)


def _serialized(method):
    @functools.wraps(method)
    def call(self,*args,**kwargs):
        with self.dispatch_lock:return method(self,*args,**kwargs)
    return call


class FeedView:
    def __init__(self, stream, portal):
        self.lock=threading.RLock()
        self.portal=portal
        self.stream=copy.deepcopy(stream)
        self.worker={}
        self.labels=None
        self.labels_deadline=0.
        self.provenance=collections.OrderedDict()
        self.pending_results=collections.OrderedDict();self.pending_bytes=0;self.last_result_seq=-1
        self.result_floor=None
        self.awaiting_keyframe=False
        self.ptz_hold=False                              # circle mode (ptz_servo): counts paused while the camera is moved or zoomed in
        self.gop=collections.deque()
        self.gop_bytes=0
        self.ordinal=None
        self.forwarded=True
        self.error=None
        # Viewers that cannot decode the native video (their stated decode limits) get a 1080p copy, made here from the
        # relayed stream only while such a viewer watches (viewer_rendition.RelayRendition). Never touches the relay.
        self.reduced=None;self.reduced_token=None;self.reduced_demand=0;self.reduced_error=None
        self.reduced_gop=collections.deque();self.reduced_gop_bytes=0;self.reduced_lock=threading.Lock()

    def reset(self, stream=None, forwarded=True):
        with self.lock:
            if stream is not None:self.stream=copy.deepcopy(stream)
            self.worker={};self.labels=None;self.gop.clear();self.gop_bytes=0;self.ordinal=None
            self.result_floor=None;self.awaiting_keyframe=False
            self.labels_deadline=0.;self.provenance.clear()
            self.pending_results.clear();self.pending_bytes=0;self.last_result_seq=-1
            self.forwarded=forwarded;self.error=None;self.reduced_error=None
        self.close_reduced()                             # another stream: a new copy from its next keyframe

    def invalidate(self, min_seq):
        with self.lock:
            self.labels=None;self.labels_deadline=0.;self.provenance.clear()
            self.pending_results.clear();self.pending_bytes=0;self.last_result_seq=-1
            self.result_floor=min_seq;self.awaiting_keyframe=True
            self.gop.clear();self.gop_bytes=0;self.ordinal=None
        with self.reduced_lock:self.reduced_gop.clear();self.reduced_gop_bytes=0

    def video_info(self):
        with self.lock:
            s=self.stream
            return dict(codec=s['codec'],w=s['width'],h=s['height'],fps=s['fps'],
                        matrix='bt709',range='limited',passthrough=True)

    def latest_labels(self):
        with self.lock:return copy.deepcopy(self.labels)

    def since_key(self):
        with self.lock:return list(self.gop)

    # ---- the reduced copy for capped viewers (offload.viewer_portal)
    def reduced_video_info(self):
        with self.lock:
            s=self.stream
            if self.reduced_error or not self.forwarded:return None
            return VR.viewer_video(s.get('width'),s.get('height'),s.get('fps'))

    def reduced_since_key(self):
        with self.reduced_lock:return list(self.reduced_gop)

    def set_reduced_viewers(self,n):
        with self.lock:self.reduced_demand=max(0,int(n))
        if not n:self.close_reduced()

    def offer_reduced(self,meta,au):
        """Every relayed AU a native viewer gets (CloudPortal.publish_video). Starts the copy at a keyframe while wanted."""
        rendition=self.reduced
        if rendition is not None and not rendition.alive():
            self.reduced_error=('viewer rendition: '+str(rendition.error or 'stopped'))[:300]
            self.close_reduced();rendition=None
        if rendition is None:
            with self.lock:
                want=self.reduced_demand>0 and not self.reduced_error and self.forwarded and meta['keyframe']
                s=self.stream
            if not want:return
            token=object()
            try:rendition=VR.RelayRendition(s['codec'],s['width'],s['height'],s.get('fps'),
                    lambda seq,capture,key,au,token=token:self._reduced_encoded(token,seq,capture,key,au))
            except Exception as exc:
                self.reduced_error=('viewer rendition: '+str(exc))[:300];return
            with self.reduced_lock:
                self.reduced,self.reduced_token=rendition,token
                self.reduced_gop.clear();self.reduced_gop_bytes=0
        rendition.offer(meta,au)

    def _reduced_encoded(self,token,seq,capture,key,au):
        with self.reduced_lock:
            if token is not self.reduced_token:return     # a closed copy's last output
            if key:self.reduced_gop.clear();self.reduced_gop_bytes=0
            if key or self.reduced_gop:
                self.reduced_gop.append((seq,capture,key,au));self.reduced_gop_bytes+=len(au)
                if len(self.reduced_gop)>P.MAX_GOP_AUS or self.reduced_gop_bytes>P.MAX_GOP_BYTES:
                    self.reduced_gop.clear();self.reduced_gop_bytes=0
        publish=getattr(self.portal.link,'publish_reduced_video',None)
        if publish:publish(canonical(self.stream['stream_id']),seq,capture,key,au)

    def close_reduced(self):
        with self.reduced_lock:
            old,self.reduced,self.reduced_token=self.reduced,None,None
            self.reduced_gop.clear();self.reduced_gop_bytes=0
        if old:old.close()

    def reduced_status(self):
        rendition=self.reduced
        if not (self.reduced_demand or rendition or self.reduced_error):return None
        return dict(viewers=self.reduced_demand,error=self.reduced_error,video=rendition.status() if rendition else None)

    def _power(self,settings):
        power=copy.deepcopy(self.worker.get('power') or dict(state=settings['power']))
        # Circle mode: the same paused state the tablet already shows (its banner and greyed counts), with the reason.
        return dict(power,state='paused',reason='camera moving') if self.ptz_hold else power

    def state(self):
        portal=self.portal.portal_state()
        fid=canonical(self.stream['stream_id'])
        roster=next((f for f in portal.get('feeds',[]) if f.get('id')==fid),{})
        with self.lock:
            settings=self.stream['settings']
            error=self.error or self.worker.get('error') or roster.get('error')
            if not self.portal.connected:error='edge worker link disconnected'
            return dict(source=dict(roster.get('source') or {},kind=fid,feed_id=fid,
                        label=roster.get('label',fid),status=roster.get('status','forwarded' if self.forwarded else 'not forwarded'),error=error),
                video=self.video_info(),runtime=dict(self.worker.get('runtime') or {},connected=self.portal.connected,
                    ready=bool(self.worker.get('ready')),error=error),models=copy.deepcopy(self.worker.get('models') or {}),
                power=self._power(settings),
                toggles=dict(copy.deepcopy(self.worker.get('toggles') or dict(counter=settings['counter'],masks=settings['masks'])),
                             **copy.deepcopy(roster.get('toggles') or {})),
                desired=copy.deepcopy(settings),
                inference_enabled=self.stream.get('inference_enabled',True),result=copy.deepcopy(self.labels),portal=portal,
                reduced=self.reduced_status(),
                recording=copy.deepcopy(roster.get('recording') or dict(on=False)),last_snapshot=roster.get('last_snapshot'))

    def add_video(self, meta, au):
        with self.lock:
            ordinal=meta.get('decode_seq',meta['seq'])
            gap=self.ordinal is not None and ordinal!=self.ordinal+1
            if gap:self.invalidate(meta['seq'])
            self.ordinal=ordinal
            if meta['keyframe']:
                self.gop.clear();self.gop_bytes=0
                if self.awaiting_keyframe:self.result_floor=meta['seq']
                self.awaiting_keyframe=False
            if not meta['keyframe'] and not self.gop:return False,gap
            if len(self.gop)>=P.MAX_GOP_AUS or self.gop_bytes+len(au)>P.MAX_GOP_BYTES:
                self.invalidate(meta['seq'])
                return False,True
            self.provenance[meta['seq']]=(meta['capture_monotonic_us'],time.monotonic())
            while len(self.provenance)>1024:self.provenance.popitem(last=False)
            self.gop.append((meta['seq'],meta['capture_monotonic_us'],meta['keyframe'],au));self.gop_bytes+=len(au)
            return True,gap


class CloudPortal:
    def __init__(self, command_proxy):
        self.lock=threading.RLock()
        self.dispatch_lock=threading.RLock()
        self.feeds={}
        self.streams={}
        self.policy={}
        self.full_state={}
        self._global_display=None
        self.connected=False
        self.link=None
        self.command_proxy=command_proxy
        self.on_reset=lambda feed:None
        self.notes=None                                  # offload.notes.NoteBook, set by the worker when it serves viewers
        self.ptz=None                                    # offload.ptz_servo.PtzServo when the worker runs circle mode
        self.ptz_reset=lambda feed:None                  # the worker's engine reset for a feed (runtime.reset_feed)

    def set_global_display(self, display):
        with self.lock:
            self._global_display = copy.deepcopy(display)

    def global_display(self):
        with self.lock:
            return copy.deepcopy(self._global_display)

    def portal_state(self):
        with self.lock:
            state=copy.deepcopy(self.full_state)
            state.setdefault('policy',copy.deepcopy(self.policy))
            state.setdefault('requested',copy.deepcopy(self.policy))
            state.setdefault('pending',False)
            state.setdefault('error',None)
            state.setdefault('revision',self.policy.get('revision',0))
            state.setdefault('feeds',[dict(id=canonical(fid),configured=True,forwarded=True,
                inference=s.get('inference_enabled',True),source={},video=dict(codec=s['codec'],w=s['width'],h=s['height'],fps=s['fps']))
                for fid,s in self.streams.items()])
            state['connected']=self.connected
            views=dict(self.feeds)
        for row in state.get('feeds',[]):
            view=views.get(row.get('id'))
            if view is None:continue
            with view.lock:
                row['ready']=bool(view.worker.get('ready'))
                row['counts']=[stack.get('shown') for stack in (view.labels or {}).get('stacks',[]) if not stack.get('skipped')]
                row['runtime_error']=view.error or view.worker.get('error')
                if view.ptz_hold and row.get('error')=='worker results stale':
                    # No results are expected while the camera is moved: not an error for the tablet or the health check.
                    state['error']=None if state.get('error')==row['id']+': worker results stale' else state.get('error')
                    row['error']=None
        return state

    @_serialized
    def set_portal_state(self,state):
        if not isinstance(state,dict):raise ValueError('invalid portal state')
        P._json(state,P.MAX_JSON)
        with self.lock:self.full_state=copy.deepcopy(state)

    @_serialized
    def set_streams(self,streams,policy):
        streams=P.validate_streams(streams)
        with self.lock:
            changed={fid for fid in self.streams.keys()|streams.keys() if self.streams.get(fid)!=streams.get(fid)}
            for fid in changed:
                view=self.feeds.get(canonical(fid))
                if fid in streams:
                    if view:view.reset(streams[fid])
                    else:self.feeds[canonical(fid)]=FeedView(streams[fid],self)
                elif view:view.reset(forwarded=False)
            self.streams=streams;self.policy=copy.deepcopy(policy)
        if self.link:
            for fid in changed:self.link.reset_feed(canonical(fid))
        return changed

    @_serialized
    def set_connected(self,connected):
        with self.lock:
            self.connected=connected;views=list(self.feeds.items())
            if not connected:self.streams={}
        if not connected:
            for fid,view in views:
                view.reset(forwarded=False)
                if self.link:self.link.reset_feed(fid)

    def command(self,feed_id,op,args):
        if not self.connected:raise ValueError('edge worker link disconnected')
        if op=='ptz':return self.ptz_command(args)     # answered here: the tablet's circle/back/stop never goes upstream as is
        with self.lock:
            actual=next((fid for fid in self.streams if canonical(fid)==feed_id),feed_id)
        result=self.command_proxy(actual,op,args)
        return {k:v for k,v in result.items() if k not in ('t','id','ok','error')}

    # ---- operator notes (offload.notes, docs/display.md (e)): answered here, never forwarded
    def notes_state(self,feed):
        notes=self.notes
        return notes.state(canonical(feed)) if notes is not None else None

    @_serialized
    def annotate(self,args,device=None,cmd_id=None):
        notes=self.notes
        if notes is None or not notes.enabled:raise ValueError('notes are not available')
        args=P.validate_annotate_args(args)
        fid=canonical(args['feed'])
        with self.lock:view=self.feeds.get(fid)
        if view is None:raise ValueError(f"unknown feed {args['feed']!r}")
        with view.lock:labels=copy.deepcopy(view.labels)
        if labels is None:raise ValueError('no current read on this feed')
        message=notes.annotate(fid,labels,args['island'],args['value'],seq=args['seq'],device=device,cmd_id=cmd_id)
        notes.decorate(labels,observe=False)
        with view.lock:                                  # the cached labels carry the note too (a viewer that joins now); freshness is untouched
            if view.labels is not None and view.labels.get('uid')==labels.get('uid'):view.labels=copy.deepcopy(labels)
        if self.link:self.link.publish_labels(fid,labels)
        return dict(message=message)

    # ---- shared freehand ink (offload.notes, docs/display.md (f)): answered here, never forwarded
    def ink_state(self,feed):
        notes=self.notes
        return notes.ink_state(canonical(feed)) if notes is not None else None

    def publish_ink(self,feed):
        if self.link:self.link.publish_ink(canonical(feed))

    @_serialized
    def ink(self,args,device=None,cmd_id=None):
        notes=self.notes
        if notes is None or not notes.enabled:raise ValueError('ink is not available')
        args=P.validate_ink_args(args)
        fid=canonical(args['feed'])
        with self.lock:view=self.feeds.get(fid)
        if view is None:raise ValueError(f"unknown feed {args['feed']!r}")
        with view.lock:
            ids={k:view.stream[k] for k in ('stream_id','session_id','config_epoch')}
            if view.labels is not None:ids.update(notes.ids_of(view.labels))
        kw=dict(seq=args['seq'],device=device,cmd_id=cmd_id,ids=ids)
        servo=self.ptz
        if args['do']=='add' and servo is not None and (servo.public_state(fid) or {}).get('state') in ('moving','settling','returning'):
            raise ValueError('the camera is moving: draw when it has stopped')
        if args['do']=='add':message=notes.ink_add(fid,args['strokes'],args['color'],**kw)
        elif args['do']=='undo':message=notes.ink_undo(fid,**kw)
        else:
            notes.clear_ink(fid,'operator',**kw);message='Cleared'
        return dict(message=message)

    @_serialized
    def on_message(self,message):
        kind=message['type']
        if kind not in ('state','result'):return
        value=message['state' if kind=='state' else 'result']
        fid=value['stream_id']
        with self.lock:
            stream=self.streams.get(fid);view=self.feeds.get(canonical(fid))
            if stream is None or P.identity(stream)!=P.identity(value):return False
        with view.lock:
            if kind=='state':view.worker=copy.deepcopy(value)
            else:
                if view.ptz_hold or view.awaiting_keyframe or (view.result_floor is not None and value['seq']<view.result_floor):return False
                provenance=view.provenance.get(value['seq'])
                now=time.monotonic()
                if provenance is None or provenance[0]!=value['capture_monotonic_us']:return False
                if now-provenance[1]>stream.get('stale_after',10.):return False
                if value['seq']<=view.last_result_seq:return False
                size=len(P._json(value,P.MAX_JSON))
                old=view.pending_results.pop(value['seq'],None)
                if old:view.pending_bytes-=old[3]
                view.pending_results[value['seq']]=(copy.deepcopy(value),now,provenance[1],size)
                view.pending_bytes+=size
                # A bounded history admits in-flight ACKs even if inference is faster
                # than the network; unsent/coalesced candidates cannot grow forever.
                while len(view.pending_results)>P.MAX_AUS or view.pending_bytes>P.MAX_QUEUE_BYTES:
                    _,old=view.pending_results.popitem(last=False);view.pending_bytes-=old[3]
        return True

    @_serialized
    def on_result_ack(self,ack):
        P.validate_result_ack(ack)
        fid=ack['stream_id']
        with self.lock:
            stream=self.streams.get(fid);view=self.feeds.get(canonical(fid))
            if stream is None or P.identity(stream)!=P.identity(ack):return False
        with view.lock:
            pending=view.pending_results.get(ack['seq'])
            if pending is None:return False
            value,queued,ingress,size=pending
            if any(value[k]!=ack[k] for k in ('seq','capture_monotonic_us','uid')):return False
            view.pending_results.pop(ack['seq']);view.pending_bytes-=size
            if view.provenance.get(value['seq'])!=(value['capture_monotonic_us'],ingress):return False
            if value['seq']<=view.last_result_seq or not ack['accepted'] or view.ptz_hold or view.awaiting_keyframe or (view.result_floor is not None and value['seq']<view.result_floor):return False
            window=stream.get('stale_after',10.)
            # queued precedes edge acceptance. Charging the entire local round trip
            # makes this conservative even with delayed ACKs and unrelated host clocks.
            deadline=min(ingress+window,queued+min(window,ack['remaining_seconds']))
            if time.monotonic()>=deadline:return False
            if self.notes is not None:self.notes.decorate(value,observe=False)   # a note set while this result was in flight
            view.labels=copy.deepcopy(value);view.labels_deadline=deadline;view.error=None
            view.last_result_seq=value['seq']
            for seq in list(view.pending_results):
                if seq<=view.last_result_seq:view.pending_bytes-=view.pending_results.pop(seq)[3]
        if self.link:self.link.publish_labels(canonical(fid),value)
        return True

    # ---- circle mode (offload.ptz_servo): the tablet's ptz commands, the state it shows, and the pause of counts
    def ptz_command(self,args):
        feed,args=P.validate_ptz_tablet_args(args)
        if self.ptz is None:raise ValueError('circle mode is not available on this server')
        return self.ptz.handle(feed,args)

    def ptz_roster(self,feed):
        """The Thor's PTZ status for a feed (its portal state row `ptz`), or None."""
        with self.lock:
            for row in self.full_state.get('feeds',[]):
                if row.get('id')==feed:return copy.deepcopy(row.get('ptz'))
        return None

    def ptz_state(self):
        """The top-level `ptz` object of the tablet's state: {feed: {enabled, state, back_saved, durations, msg, home_preset, return_in_s?}}; None when
        no feed has PTZ (the tablet then sees no `ptz` key at all)."""
        servo=self.ptz
        if servo is None:return None
        out={fid:entry for fid in P.PTZ_FEEDS for entry in [servo.public_state(fid)] if entry is not None}
        return out or None

    def ptz_held(self,feed):
        view=self.feeds.get(canonical(feed))
        return bool(view and view.ptz_hold)

    def ptz_set_hold(self,feed,on):
        """Pause (on) or resume counts for a feed. On: viewers get empty labels at once and results are dropped. Off: results from
        the first frame after the camera settled plus 1.5 s of autofocus on, and the engines start clean (reset_feed)."""
        view=self.feeds.get(canonical(feed))
        if view is None:return
        if self.notes is not None:self.notes.clear_ink(feed,'camera move')   # ink is pinned to the picture, not the scene
        if on:
            with view.lock:view.ptz_hold=True
            self.clear_results(feed)
            return
        with view.lock:
            latest=max(view.provenance,default=0)
            fps=float(view.stream.get('fps') or 20)
            view.result_floor=max(view.result_floor or 0,latest+int(AUTOFOCUS_S*fps)+1)
            view.ptz_hold=False
            inference=view.stream.get('inference_enabled',True)
        self.clear_results(feed)
        if inference:self.ptz_reset(feed)

    @_serialized
    def clear_results(self, feed):
        """Drop what the feed showed before an action: cached labels, ACK candidates, queued results.
        Viewers get empty labels at once; the video is not touched (reset_feed is for decoder resets)."""
        with self.lock:
            view = self.feeds.get(canonical(feed))
        if view is None:
            return
        with view.lock:
            view.labels = None
            view.labels_deadline = 0.
            view.pending_results.clear()
            view.pending_bytes = 0
        self.on_reset(feed)
        if self.link:
            self.link.publish_labels(canonical(feed), dict(uid='reset-' + str(uuid.uuid4()), seq=0, stacks=[], instances=[]))

    @_serialized
    def reset_feed(self, meta):
        fid=meta['stream_id']
        with self.lock:
            view=self.feeds.get(canonical(fid));stream=self.streams.get(fid)
            if stream is None or P.identity(stream)!=P.identity(meta):return
        view.invalidate(meta['seq'])
        self.on_reset(fid)
        if self.link:self.link.reset_feed(canonical(fid))

    @_serialized
    def publish_video(self,meta,au):
        fid=meta['stream_id']
        with self.lock:
            stream=self.streams.get(fid);view=self.feeds.get(canonical(fid))
            if stream is None or P.identity(stream)!=P.identity(meta):return
        accepted,gap=view.add_video(meta,au)
        if gap:
            self.on_reset(fid)
            if self.link:self.link.reset_feed(canonical(fid))
        if accepted and self.link:self.link.publish_video(canonical(fid),meta['seq'],meta['capture_monotonic_us'],meta['keyframe'],au)
        if accepted:view.offer_reduced(meta,au)

    @_serialized
    def tick(self):
        with self.lock:views=list(self.feeds.items())
        for fid,view in views:
            with view.lock:
                now=time.monotonic()
                for seq,pending in list(view.pending_results.items()):
                    if now>=pending[2]+view.stream.get('stale_after',10.):
                        view.pending_bytes-=view.pending_results.pop(seq)[3]
                if view.labels is None or time.monotonic()<view.labels_deadline:continue
                view.labels=None;view.error='worker results stale'
                empty=dict(uid='stale-'+str(uuid.uuid4()),seq=0,stacks=[],instances=[])
            if self.link:self.link.publish_labels(fid,empty)

    def health(self,health):
        with self.lock:
            portal=self.portal_state();streams=copy.deepcopy(self.streams);policy=copy.deepcopy(self.policy)
        health=dict(health,portal=portal,policy=policy)
        errors=[]
        for feed in policy.get('inference_feeds',[]):
            if feed not in streams:errors.append(f'{feed}: inference stream unavailable')
        for row in portal.get('feeds',[]):
            if row.get('error') or (row.get('source') or {}).get('error'):
                error=row.get('error') or row['source']['error'];errors.append(f"{row.get('id')}: {error}")
                fid=row.get('id')
                if fid in health['feeds']:health['feeds'][fid]['error']=str(error)
        with self.lock:views=list(self.feeds.items())
        for fid,view in views:
            with view.lock:error=view.error
            if error and fid in health['feeds']:
                health['feeds'][fid]['error']=error;errors.append(f'{fid}: {error}')
        if portal.get('error'):errors.append(str(portal['error']))
        if errors:health.update(ready=False,error='; '.join(errors)[:1000])
        return health
