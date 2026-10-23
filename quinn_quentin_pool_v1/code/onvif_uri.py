#!/usr/bin/env python3
"""onvif_uri.py - READ-ONLY ONVIF query of a site PTZ camera: GetCapabilities -> media XAddr, GetProfiles (name, token,
encoder, resolution, fps), GetStreamUri (RTP-Unicast / RTSP) per profile. No login (these cameras answer anonymously),
no Set* / PTZ / imaging calls. Stdlib only.

  python3 onvif_uri.py 192.168.1.102          -> JSON on stdout (URIs are printed as the camera returns them: no creds)
"""
import json, re, sys, urllib.request

ENV = ('<?xml version="1.0" encoding="UTF-8"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
       'xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
       'xmlns:tt="http://www.onvif.org/ver10/schema"><s:Body>{}</s:Body></s:Envelope>')


def call(url, body):
    req = urllib.request.Request(url, ENV.format(body).encode(), {'Content-Type': 'application/soap+xml; charset=utf-8'})
    return urllib.request.urlopen(req, timeout=8).read().decode('utf-8', 'replace')


def tags(xml, tag):
    return re.findall(rf'<[^>]*:?{tag}[^>]*>(.*?)</[^>]*:?{tag}>', xml, re.S)


def main(ip):
    dev = f'http://{ip}/onvif/device_service'
    cap = call(dev, '<tds:GetCapabilities><tds:Category>Media</tds:Category></tds:GetCapabilities>')
    xa = re.findall(r'<[^>]*XAddr>(http[^<]*media[^<]*)</', cap, re.I) or [dev]
    media = xa[0]
    prof = call(media, '<trt:GetProfiles/>')
    out = dict(ip=ip, media_xaddr=media, profiles=[])
    for blk in re.findall(r'<trt:Profiles\b(.*?)</trt:Profiles>', prof, re.S):
        tok = re.search(r'token="([^"]+)"', blk)
        tok = tok.group(1) if tok else None
        vec = re.search(r'VideoEncoderConfiguration\b.*?</[^>]*VideoEncoderConfiguration>', blk, re.S)
        v = vec.group(0) if vec else ''
        p = dict(token=tok, name=(tags(blk, 'Name') or [None])[0], encoding=(tags(v, 'Encoding') or [None])[0],
                 width=(tags(v, 'Width') or [None])[0], height=(tags(v, 'Height') or [None])[0],
                 fps=(tags(v, 'FrameRateLimit') or [None])[0], bitrate=(tags(v, 'BitrateLimit') or [None])[0])
        try:
            su = call(media, '<trt:GetStreamUri><trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream><tt:Transport>'
                             f'<tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup><trt:ProfileToken>{tok}'
                             '</trt:ProfileToken></trt:GetStreamUri>')
            u = re.search(r'<[^>]*Uri>([^<]*)</', su)
            p['uri'] = re.sub(r'//[^/@]*@', '//', u.group(1)).replace('&amp;', '&') if u else None
        except Exception as e:
            p['uri_error'] = repr(e)
        out['profiles'].append(p)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
