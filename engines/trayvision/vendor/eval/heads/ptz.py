import urllib.request,time,subprocess,cv2,sys
import os; SP=os.environ.get("PTZ_SP","/tmp")
PTZ="http://192.168.1.129/onvif/ptz_service"; NS='xmlns="http://www.onvif.org/ver20/ptz/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema"'
def call(b):
    r=urllib.request.Request(PTZ,data=('<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>'+b+'</s:Body></s:Envelope>').encode(),headers={"Content-Type":"application/soap+xml"})
    return urllib.request.urlopen(r,timeout=4).status
def stop(): call(f'<Stop {NS}><ProfileToken>000</ProfileToken><PanTilt>true</PanTilt><Zoom>true</Zoom></Stop>')
def z(v,t): call(f'<ContinuousMove {NS}><ProfileToken>000</ProfileToken><Velocity><tt:Zoom x="{v}"/></Velocity></ContinuousMove>'); time.sleep(t); stop()
def pt(x,y,t): call(f'<ContinuousMove {NS}><ProfileToken>000</ProfileToken><Velocity><tt:PanTilt x="{x}" y="{y}"/></Velocity></ContinuousMove>'); time.sleep(t); stop()
def home(): call(f'<GotoPreset {NS}><ProfileToken>000</ProfileToken><PresetToken>2</PresetToken></GotoPreset>')
def grab(n='fx'):
    subprocess.run(f"ffmpeg -nostdin -v error -y -rtsp_transport tcp -i rtsp://192.168.1.129:554/media/live/1/1 -frames:v 1 -vf scale=960:-1 {SP}/{n}.jpg",shell=True)
    return round(cv2.Laplacian(cv2.imread(f'{SP}/{n}.jpg',0),cv2.CV_64F).var(),1)
