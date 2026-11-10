# Holds .129 focus: after any zoom the camera drops focus at ~32 s unless it gets a PTZ command; a harmless Stop every 20 s holds it (measured 2026-10-31).
import time
from ptz import stop
while True:
    try: stop()
    except Exception as e: print('keeper',e,flush=True)
    time.sleep(20)
