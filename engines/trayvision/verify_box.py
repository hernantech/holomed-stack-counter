#!/usr/bin/env python3
"""In-container checks for the engine box (run with venv_app's python): GPU, NVIDIA GStreamer elements, ORT CUDA EP, and the
sm_110 CoLSR kernel vs the pure-PyTorch reference. Adapted from ~/holomed/setup/verify_app.py (Thor). Exit 1 on a hard failure.
  docker exec tvbox-engine /home/holomedx/holomed/venv_app/bin/python /opt/holomed/app/engines/trayvision/verify_box.py"""
import importlib.util, os, sys, time
import numpy as np, torch
APP = os.environ.get('TV_COLSR_APP', '/opt/holomed/app'); bad = []
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
print('torch', torch.__version__, '| numpy', np.__version__, np.__file__)
print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), '| arch list has sm_110:', 'sm_110' in torch.cuda.get_arch_list())
if torch.cuda.get_device_capability(0) != (11, 0): bad.append('gpu capability')
import gi
gi.require_version('Gst', '1.0'); from gi.repository import Gst; Gst.init(None)
el = {e: bool(Gst.ElementFactory.find(e)) for e in ('nvv4l2decoder', 'nvv4l2h265enc', 'nvvidconv', 'rtspsrc')}
print('gstreamer', Gst.version_string(), el)
import onnxruntime as ort, onnx
from onnx import helper, TensorProto, numpy_helper
W = numpy_helper.from_array(np.random.rand(8, 3, 3, 3).astype(np.float32), 'W')
g = helper.make_graph([helper.make_node('Conv', ['x', 'W'], ['y'], pads=[1, 1, 1, 1])], 'g',
    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3, 64, 64])], [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 8, 64, 64])], [W])
mdl = helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)]); mdl.ir_version = 9
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(mdl.SerializeToString(), so, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
print('ort', ort.__version__, 'session providers:', s.get_providers())
if s.get_providers()[0] != 'CUDAExecutionProvider': bad.append('ort cuda ep')
import MultiScaleDeformableAttention as C
spec = importlib.util.spec_from_file_location('msda', APP + '/colsr/CoLSR/models/GroundingDINO/ms_deform_attn.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
torch.manual_seed(0); dev = 'cuda'
shapes = torch.tensor([[100, 76], [50, 38], [25, 19], [13, 10]], device=dev)
start = torch.cat([shapes.new_zeros(1), (shapes[:, 0] * shapes[:, 1]).cumsum(0)[:-1]]); S = int((shapes[:, 0] * shapes[:, 1]).sum())
value = torch.randn(1, S, 8, 32, device=dev); loc = torch.rand(1, S, 8, 4, 4, 2, device=dev)
aw = torch.rand(1, S, 8, 4, 4, device=dev); aw = aw / aw.sum((-1, -2), keepdim=True)
fast = lambda: C.ms_deform_attn_forward(value, shapes, start, loc, aw, 64)
slow = lambda: m.multi_scale_deformable_attn_pytorch(value, shapes, loc, aw)
def t(f, n=5):
    f(); torch.cuda.synchronize(); s0 = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - s0) / n
d = float((fast() - slow()).abs().max())
print(f'colsr kernel {C.__file__}: max |kernel-reference| {d:.2e} | kernel {t(fast) * 1e3:.1f} ms vs pytorch {t(slow) * 1e3:.1f} ms per layer')
if not d < 1e-4: bad.append('colsr kernel parity')
print('VERIFY', 'OK' if not bad else 'FAIL ' + ', '.join(bad)); sys.exit(1 if bad else 0)
