# amd64 environment provenance

`thor-app.txt` and `thor-hf.txt` are read-only captures of the Thor freezes on 2026-11-12.
`amd64-app.txt` and `amd64-hf.txt` pin the runtime dependency closure from those captures.
Torch 2.14.1+cu130 and torchvision 0.29.1+cu130 are retained: H100 driver 580.178.04 reports CUDA 13.0.
Python 3.12 and Ubuntu 24.04 match Thor. CUDA build/runtime image: 13.0.2.
The CoLSR extension is rebuilt from the pinned submodule for sm_90 using deploy/cloud/build_colsr.py.
`contourpy==1.0.7` is provided by Ubuntu's python3-contourpy (same source as Thor), because that release has no cp312 wheel.

The following full-freeze entries are not installed by pip. They are host OS/desktop/Jetson components,
unused auxiliary tools, apt-provided packages, or the extension rebuilt above. This is an engine-only
image: Jetson TensorRT/GStreamer acceleration and unused CLIP are not required by its live flags.

```text
appdirs==1.4.4
attrs==23.2.0
Babel==2.10.3
bcrypt==3.2.2
blinker==1.9.0
Brlapi==0.8.5
Brotli==1.1.0
clip @ git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40
cloud-init==26.1
configobj==5.0.8
contourpy==1.0.7
cpuset==1.6
cryptography==41.0.7
cuda-bindings==13.4.4
cuda-pathfinder==1.8.4
cuda-toolkit==13.0.3.0
cupshelpers==1.0
dbus-python==1.3.2
decorator==5.1.1
defer==1.0.6
distro==1.9.0
distro-info==1.7+build1
duplicity==2.1.4
fasteners==0.18
Flask==3.1.3
fs==2.4.16
httplib2==0.20.4
importlib_metadata==10.2.0
iniconfig==1.1.1
itsdangerous==2.2.0
Jetson.GPIO==2.1.13
jsonpatch==1.32
jsonpointer==2.0
jsonschema==4.10.3
language-selector==0.1
launchpadlib==1.11.0
lazr.restfulclient==0.14.6
lazr.uri==1.0.6
lazy-importer==0.1.0
louis==3.29.0
lxml==5.2.1
lz4==4.0.2+dfsg
Mako==1.3.2.dev0
markdown-it-py==3.0.0
mdurl==0.1.2
monotonic==1.6
nvidia-cublas==13.1.1.3
nvidia-cuda-cupti==13.0.85
nvidia-cuda-nvrtc==13.0.88
nvidia-cuda-runtime==13.0.96
nvidia-cudnn-cu13==9.24.0.43
nvidia-cufft==12.0.0.61
nvidia-cufile==1.15.1.6
nvidia-curand==10.4.0.35
nvidia-cusolver==12.0.4.66
nvidia-cusparse==12.6.3.3
nvidia-cusparselt-cu13==0.8.1
nvidia-ml-py==13.615.71
nvidia-nccl-cu13==2.30.7
nvidia-nvjitlink==13.4.92
nvidia-nvshmem-cu13==3.4.5
nvidia-nvtx==13.0.85
oauthlib==3.2.2
olefile==0.46
onboard==1.4.1
PAM==0.4.2
pandas==2.1.4+dfsg
paramiko==2.12.0
pexpect==4.9.0
pluggy==1.4.0
ptyprocess==0.7.0
pycairo==1.25.1
pycups==2.0.1
Pygments==2.17.2
PyGObject==3.48.2
PyICU==2.12
PyJWT==2.7.0
PyNaCl==1.5.0
PyOpenGL==3.1.7
pyrsistent==0.20.0
pyserial==3.5
pytest==7.4.4
python-apt==2.7.7+ubuntu5.2
python-dbusmock==0.31.1
python-debian==0.1.49+ubuntu2
pyxdg==0.28
rich==13.7.1
systemd-python==235
tensorrt==10.16.2.10
tensorrt_dispatch==10.16.2.10
tensorrt_lean==10.16.2.10
ubuntu-drivers-common==0.0.0
ubuntu-pro-client==8001
ufoLib2==0.16.0
unicodedata2==15.1.0
urwid==2.6.10
wadllib==1.3.6
Werkzeug==3.1.9
xdg==5
xkit==0.0.0
zipp==4.1.2
```

Additional resolver changes, if any, are recorded below after the build.
