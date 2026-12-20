"""Best-effort local CPU sensor sampling and matched G6 report comparisons."""
from contextlib import suppress
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time


def windows_sample():
    import ctypes as c
    # PROCESSOR_POWER_INFORMATION, one record for each logical processor.
    records=((c.c_uint32*6)*(os.cpu_count() or 1))()
    status=c.WinDLL("powrprof.dll").CallNtPowerInformation(11,None,0,c.byref(records),c.sizeof(records))
    if status:
        return {}
    mhz=[r[2] for r in records if r[2]]
    limits=[100*r[3]/r[1] for r in records if r[1] and r[3]]
    return dict(mhz=statistics.mean(mhz) if mhz else None,
                frequency_limit_percent=min(limits) if limits else None)


def windows_temperature():
    # Opt in only. A separate PowerShell process can affect benchmark timings.
    command=("$ErrorActionPreference='Stop';"
             "$r=Get-CimInstance -Namespace root/LibreHardwareMonitor -ClassName Sensor | "
             "Where-Object { $_.SensorType -eq 'Temperature' -and $_.Identifier -match '/(amd|intel)cpu/' };"
             "if ($r) { ($r | Measure-Object Value -Maximum).Maximum.ToString([CultureInfo]::InvariantCulture) }")
    exe=Path(os.environ["SystemRoot"])/"System32/WindowsPowerShell/v1.0/powershell.exe"
    out=subprocess.run([str(exe),"-NoProfile","-NonInteractive","-Command",command],
                       capture_output=True,timeout=6,creationflags=subprocess.CREATE_NO_WINDOW)
    return float(out.stdout) if out.returncode==0 and out.stdout.strip() else None


def linux_sample():
    root=Path("/sys/devices/system/cpu")
    def values(paths):
        for path in paths:
            try:
                yield int(path.read_text().strip())
            except (OSError,ValueError):
                pass
    freqs=list(values(root.glob("cpu[0-9]*/cpufreq/scaling_cur_freq")))
    temps=[]
    for name in Path("/sys/class/hwmon").glob("hwmon*/name"):
        try:
            if name.read_text().strip() in ("k10temp","coretemp","zenpower","cpu_thermal"):
                temps.extend(values(name.parent.glob("temp*_input")))
        except OSError:
            pass
    counts=list(values(root.glob("cpu[0-9]*/thermal_throttle/core_throttle_count")))
    return dict(mhz=statistics.mean(freqs)/1000 if freqs else None,
                temperature_c=max(temps)/1000 if temps else None,
                throttle_count=sum(counts) if counts else None)


def aggregate(samples):
    def column(key):
        return [r[key] for r in samples if r.get(key) is not None and math.isfinite(r[key])]
    freq=column("mhz")
    limits=column("frequency_limit_percent")
    temp=column("temperature_c")
    events=column("throttle_count")
    return dict(cpu_samples=len(samples),median_mhz=statistics.median(freq) if freq else None,
                peak_cpu_c=max(temp,default=None),min_frequency_limit_percent=min(limits,default=None),
                frequency_cap_observed=min(limits)<100 if limits else None,
                thermal_counter_increased=events[-1]>events[0] if len(events)>1 else None)


class Monitor:
    def __init__(self,folder,lhm=False):
        self.folder=folder
        self.lhm=lhm and os.name=="nt"
        self.samples=[]
        self.stop=threading.Event()

    def collect(self):
        start=time.monotonic()
        next_temperature=start
        while not self.stop.is_set():
            now=time.monotonic()
            try:
                row=windows_sample() if os.name=="nt" else linux_sample()
                if self.lhm and now>=next_temperature:
                    next_temperature=now+15
                    try:
                        row["temperature_c"]=windows_temperature()
                    except (OSError,ValueError,KeyError,subprocess.TimeoutExpired):
                        self.lhm=False
                if any(v is not None for v in row.values()):
                    self.samples.append(dict(seconds=round(now-start,3),**row))
            except (OSError,ValueError,AttributeError):
                break
            self.stop.wait(2)

    def __enter__(self):
        self.worker=threading.Thread(target=self.collect,daemon=True)
        self.worker.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.worker.join()
        if self.samples:
            with suppress(OSError), (self.folder/"sensors.csv").open("w",newline="",encoding="utf8") as f:
                writer=csv.DictWriter(f,fieldnames=["seconds","mhz","frequency_limit_percent",
                                                    "temperature_c","throttle_count"])
                writer.writeheader()
                writer.writerows(self.samples)


def comparison_key(manifest,workload):
    # Deliberately exclude executable hash and directory names for build comparisons.
    keys=("cpu_name","processor","platform","environment","external_limits_claimed",
          "thread_counts","repeats","steps","kernel_profile","requested_cpu_backend",
          "tokenizer_file_sha256","effective_cpu_backends","lhm")
    identity={k:manifest[k] for k in keys}
    identity.update(workload=workload,sources=[s["sha256"] for s in manifest["sources"]],
                    hardware={k:v for k,v in manifest["hardware"].items() if k!="msvc_full_version"})
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()


def regression(folder,report):
    if any(r["runs"]<3 for r in report["results"]):
        return None
    candidates=[]
    for file in folder.parent.glob("*/summary.json"):
        if file.parent==folder or file.is_symlink():
            continue
        try:
            if file.stat().st_size>4*1024*1024:
                continue
            previous=json.loads(file.read_bytes())
            if (previous.get("status")!="completed" or previous.get("comparison_key")!=report["comparison_key"]
                    or previous.get("build")==report["build"] or not previous.get("build")):
                continue
            rates={r["threads"]:float(r["median_segment_tokens_per_second"]) for r in previous["results"] if r["runs"]>=3}
            if set(rates)!={r["threads"] for r in report["results"]} or not all(math.isfinite(x) and x>0 for x in rates.values()):
                continue
            candidates.append((file.stat().st_mtime_ns,str(file),previous["build"],rates))
        except (OSError,ValueError,TypeError,AttributeError,KeyError,OverflowError):
            continue
    if not candidates:
        return None
    _,path,build,rates=max(candidates)
    changes={str(r["threads"]):100*(r["median_segment_tokens_per_second"]/rates[r["threads"]]-1)
             for r in report["results"]}
    return dict(baseline=path,build=build,change_percent=changes,
                warnings=[int(k) for k,v in changes.items() if v<=-5])
