"""Dependency-free forwarding and inference policy shared by edge and clients."""
import math

FEED_IDS = ('realsense', 'ptz5x', 'ptz20x')
DEFAULT = dict(revision=0, mode='single', priority_feed='ptz5x', inference_feeds=['ptz5x'],
               primary_profile='native', preview_profile='480p')
PROFILES = {'1080p': (1920, 1080, 12, 3000000), '720p': (1280, 720, 10, 1500000),
            '480p': (854, 480, 8, 800000),
            # Not a policy choice: a local viewer that cannot decode a feed's native video (offload.portal).
            'viewer': (1920, 1080, 20, 4000000)}


def forwarded_feeds(policy):
    return [f for f in FEED_IDS if policy['mode'] != 'single' or f == policy['priority_feed']]


def profile_for(policy, feed_id):
    if feed_id not in forwarded_feeds(policy):
        raise ValueError('feed is not forwarded')
    return policy['preview_profile'] if policy['mode'] == 'priority' and feed_id != policy['priority_feed'] else policy['primary_profile']


def normalize_policy(update, current=None, available=None):
    if not isinstance(update, dict) or set(update) - set(DEFAULT):
        raise ValueError('unknown or invalid policy fields')
    policy = dict(DEFAULT if current is None else current)
    policy.update(update)
    if type(policy.get('revision')) is not int or policy['revision'] < 0:
        raise ValueError('revision must be a nonnegative integer')
    if policy.get('mode') not in ('single', 'priority', 'all'):
        raise ValueError('mode must be single, priority or all')
    if policy.get('priority_feed') not in FEED_IDS:
        raise ValueError('unknown priority feed')
    if policy.get('primary_profile') not in ('native', '1080p', '720p'):
        raise ValueError('primary profile must be native, 1080p or 720p')
    if policy.get('preview_profile') not in ('720p', '480p'):
        raise ValueError('preview profile must be 720p or 480p')
    forwarded = forwarded_feeds(policy)
    if current is None or any(k in update and update[k] != current.get(k) for k in ('mode', 'priority_feed')):
        if 'inference_feeds' not in update:
            policy['inference_feeds'] = list(FEED_IDS) if policy['mode'] == 'all' else [policy['priority_feed']]
    infer = policy.get('inference_feeds')
    if not isinstance(infer, list) or any(not isinstance(f, str) for f in infer) or len(set(infer)) != len(infer):
        raise ValueError('inference_feeds must be a unique list')
    if not set(infer) <= set(forwarded):
        raise ValueError('inference feeds must be forwarded')
    policy['inference_feeds'] = [f for f in FEED_IDS if f in infer]
    if available is not None and not set(forwarded) <= set(available):
        raise ValueError('all forwarded feeds must be configured')
    return policy


def profile_settings(profile, width, height):
    if type(width) is not int or type(height) is not int or width < 2 or height < 2:
        raise ValueError('source dimensions must be positive integers of at least 2 pixels')
    if profile == 'native':
        return dict(width=width, height=height, fps=None, bitrate=None)
    if profile not in PROFILES:
        raise ValueError('unknown profile')
    wmax, hmax, fps, bitrate = PROFILES[profile]
    scale = min(1, wmax / width, hmax / height)
    return dict(width=max(2, int(math.floor(width * scale / 2)) * 2),
                height=max(2, int(math.floor(height * scale / 2)) * 2), fps=fps, bitrate=bitrate)
