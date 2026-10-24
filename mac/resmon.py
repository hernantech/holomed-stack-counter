#!/usr/bin/env python
"""resmon.py - resource monitor for local (Mac) runs of the counter: CPU, RAM, GPU, for a process tree and the machine.

In-process (GUI, qq --profile):
    m = ResourceMonitor(interval=1.0, csv_path='out/x_resources.csv').start()
    m.latest() -> dict of the newest sample; m.history(120) -> last 120 samples; m.summary() -> mean / peak; m.stop()
Standalone:
    python resmon.py --pid PID [--interval 1] [--csv out.csv]   profile PID + its children until it exits (or Ctrl-C)
    python resmon.py [--csv out.csv] -- CMD ...                  run CMD and profile it

Per sample:
    proc_cpu_pct      CPU of the process tree (the process + all children, e.g. ffmpeg); 100 = one full core
    proc_rss_gb       resident memory of the tree; proc_threads, proc_n (processes in the tree)
    sys_cpu_pct       whole machine, 0-100 over all cores; sys_cpu_p / sys_cpu_e = mean over the P / E cores
    sys_mem_used_gb, sys_mem_avail_gb, sys_mem_pct, swap_used_gb
    gpu_util_pct      Apple GPU "Device Utilization %" (ioreg, no sudo); gpu_renderer_pct, gpu_tiler_pct
    gpu_mem_gb        GPU driver "In use system memory" (unified memory the GPU holds, all processes)
    load1             1-min load average
Not measured (needs sudo powermetrics): power, temperatures, ANE and media-engine (VideoToolbox decode) activity.
"""
import argparse, csv, os, re, subprocess, sys, threading, time

FIELDS = ['t', 'proc_cpu_pct', 'proc_rss_gb', 'proc_threads', 'proc_n', 'sys_cpu_pct', 'sys_cpu_p', 'sys_cpu_e',
          'sys_mem_used_gb', 'sys_mem_avail_gb', 'sys_mem_pct', 'swap_used_gb', 'gpu_util_pct', 'gpu_renderer_pct',
          'gpu_tiler_pct', 'gpu_mem_gb', 'load1']
GB = 2 ** 30
_IOREG = re.compile(r'"(Device Utilization %|Renderer Utilization %|Tiler Utilization %|In use system memory)"=(\d+)')


def _n_perf_cores():
    if sys.platform.startswith('linux'):
        return None                                   # no P / E split to read (and Linux's sysctl only prints an error)
    try:
        return int(subprocess.check_output(['sysctl', '-n', 'hw.perflevel0.logicalcpu'], text=True))
    except Exception:
        return None


_JETSON_LOAD = ('/sys/devices/gpu.0/load', '/sys/devices/platform/gpu.0/load')   # NVIDIA Jetson: GPU load in per mille


def gpu_stats():
    """Apple GPU utilisation from the IOAccelerator PerformanceStatistics (no sudo). {} if unavailable. On Linux (a Jetson) the
    GPU load from sysfs (no sudo); its memory is the system RAM, so there is no separate GPU memory figure."""
    if sys.platform.startswith('linux'):
        for f in _JETSON_LOAD:
            try:
                with open(f) as fh:
                    return dict(gpu_util_pct=round(int(fh.read().strip()) / 10, 1))
            except (OSError, ValueError):
                continue
        return {}
    try:
        s = subprocess.run(['ioreg', '-r', '-d', '1', '-w', '0', '-c', 'IOAccelerator'], capture_output=True, text=True,
                           timeout=2).stdout
    except Exception:
        return {}
    v = dict((k, int(x)) for k, x in _IOREG.findall(s))
    if not v:
        return {}
    return dict(gpu_util_pct=v.get('Device Utilization %'), gpu_renderer_pct=v.get('Renderer Utilization %'),
                gpu_tiler_pct=v.get('Tiler Utilization %'),
                gpu_mem_gb=round(v['In use system memory'] / GB, 3) if 'In use system memory' in v else None)


class ResourceMonitor:
    def __init__(self, pid=None, interval=1.0, csv_path=None, keep=3600):
        import psutil
        self.ps, self.pid, self.interval, self.keep = psutil, pid or os.getpid(), interval, keep
        self.csv_path = os.path.abspath(csv_path) if csv_path else None
        self.root = psutil.Process(self.pid)
        self.procs = {}  # pid -> psutil.Process (cpu_percent needs the same object across calls)
        self.samples, self.lock, self.stop_ev = [], threading.Lock(), threading.Event()
        self.n_p = _n_perf_cores()
        self.t0 = time.time()
        self.thread = None
        psutil.cpu_percent(None, percpu=True)  # prime

    def _tree(self):
        try:
            ps = [self.root] + self.root.children(recursive=True)
        except self.ps.NoSuchProcess:
            return None
        live = {}
        for p in ps:
            q = self.procs.get(p.pid)
            if q is None:
                q = p
                try:
                    q.cpu_percent(None)  # prime: the first call always returns 0
                except self.ps.Error:
                    continue
            live[p.pid] = q
        self.procs = live
        return list(live.values())

    def sample(self):
        ps = self.ps
        tree = self._tree()
        if tree is None:
            return None
        cpu = rss = thr = 0.0
        for p in tree:
            try:
                with p.oneshot():
                    cpu += p.cpu_percent(None)
                    rss += p.memory_info().rss
                    thr += p.num_threads()
            except ps.Error:
                pass
        per = ps.cpu_percent(None, percpu=True)
        vm, sw = ps.virtual_memory(), ps.swap_memory()
        n_p = self.n_p if self.n_p and self.n_p < len(per) else None
        s = dict(t=round(time.time() - self.t0, 2), proc_cpu_pct=round(cpu, 1), proc_rss_gb=round(rss / GB, 3),
                 proc_threads=int(thr), proc_n=len(tree), sys_cpu_pct=round(sum(per) / len(per), 1),
                 sys_cpu_p=round(sum(per[:n_p]) / n_p, 1) if n_p else None,
                 sys_cpu_e=round(sum(per[n_p:]) / (len(per) - n_p), 1) if n_p else None,
                 sys_mem_used_gb=round((vm.total - vm.available) / GB, 2), sys_mem_avail_gb=round(vm.available / GB, 2),
                 sys_mem_pct=vm.percent, swap_used_gb=round(sw.used / GB, 2), load1=round(os.getloadavg()[0], 2))
        s.update(gpu_stats())
        return s

    def _run(self):
        fh = w = None
        if self.csv_path:
            os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            fh = open(self.csv_path, 'w', newline='')
            w = csv.DictWriter(fh, FIELDS, extrasaction='ignore'); w.writeheader()
        nxt = time.monotonic()
        while not self.stop_ev.is_set():
            s = self.sample()
            if s is None:
                break
            with self.lock:
                self.samples.append(s)
                del self.samples[:-self.keep]
            if w:
                w.writerow(s); fh.flush()
            nxt += self.interval
            self.stop_ev.wait(max(0.0, nxt - time.monotonic()))
        if fh:
            fh.close()

    def start(self):
        self.thread = threading.Thread(target=self._run, name='resmon', daemon=True)
        self.thread.start()
        return self

    def stop(self):
        self.stop_ev.set()
        if self.thread:
            self.thread.join(timeout=5)
        return self.summary()

    def latest(self):
        with self.lock:
            return dict(self.samples[-1]) if self.samples else {}

    def history(self, n=120):
        with self.lock:
            return [dict(s) for s in self.samples[-n:]]

    def summary(self):
        with self.lock:
            S = list(self.samples)
        out = dict(n=len(S), seconds=S[-1]['t'] if S else 0, csv=self.csv_path)
        for k in FIELDS[1:]:
            v = [s[k] for s in S if s.get(k) is not None]
            if v:
                out[k] = dict(mean=round(sum(v) / len(v), 2), peak=round(max(v), 2))
        return out


def fmt(summary):
    keys = [('proc_cpu_pct', 'tree CPU %'), ('proc_rss_gb', 'tree RSS GB'), ('sys_cpu_pct', 'machine CPU %'),
            ('sys_mem_used_gb', 'machine RAM used GB'), ('swap_used_gb', 'swap GB'), ('gpu_util_pct', 'GPU util %'),
            ('gpu_mem_gb', 'GPU mem GB')]
    rows = [f"  {lab:<20} mean {summary[k]['mean']:>8}  peak {summary[k]['peak']:>8}" for k, lab in keys if k in summary]
    return f"resources over {summary['seconds']} s ({summary['n']} samples)" + (f" -> {summary['csv']}" if summary.get('csv') else '') \
        + '\n' + '\n'.join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pid', type=int, default=0)
    ap.add_argument('--interval', type=float, default=1.0)
    ap.add_argument('--csv', default='')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
    child = None
    if cmd:
        child = subprocess.Popen(cmd)
        pid = child.pid
    elif a.pid:
        pid = a.pid
    else:
        ap.error('give --pid PID or -- CMD ...')
    m = ResourceMonitor(pid, a.interval, a.csv or None).start()
    try:
        while m.thread.is_alive():
            time.sleep(0.5)
            if child and child.poll() is not None:
                break
    except KeyboardInterrupt:
        pass
    print(fmt(m.stop()), file=sys.stderr)
    if child:
        sys.exit(child.wait())


if __name__ == '__main__':
    main()
