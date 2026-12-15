import json
import time
import torch
import os
from collections import defaultdict

from torch.profiler import ProfilerAction, schedule


class Profile:
    def __init__(self, model, name="model", schedule=None):
        self.name_map = self._build_name_map(model, name)
        self.events = []
        self.handles = []
        self.schedule = schedule if schedule is not None else torch.profiler.schedule(wait=0, warmup=0, active=1)
        self.cur_step = 0
        self.starts = []

    def _build_name_map(self, model, name="model"):
        name_map = {}
        for full_name, module in model.named_modules():
            if full_name == "":
                full_name = name

            if self._is_leaf(module):
                name_map[module] = module.__class__.__name__
            else:
                name_map[module] = f"{full_name}: {module.__class__.__name__}"

        return name_map

    def _is_leaf(self, module):
        return len(list(module.children())) == 0

    def _forward_pre_hook(self, module, inputs):
        if self.schedule(self.cur_step) == ProfilerAction.NONE:
            pass
        else:
            start = torch.cuda.Event(enable_timing=True)
            self.starts.append(start)
            start.record()

    def _forward_post_hook(self, module, inputs, outputs):
        if self.schedule(self.cur_step) == ProfilerAction.NONE:
            pass
        else:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            start = self.starts.pop()
            if self.schedule(self.cur_step) in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE):
                self.events.append(('forward', self.name_map[module], start, end))

    def _backward_pre_hook(self, module, grad_output):
        if self.schedule(self.cur_step) == ProfilerAction.NONE:
            pass
        else:
            start = torch.cuda.Event(enable_timing=True)
            self.starts.append(start)
            start.record()

    def _backward_post_hook(self, module, grad_input, grad_output):
        if self.schedule(self.cur_step) == ProfilerAction.NONE:
            pass
        else:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            start = self.starts.pop()
            if self.schedule(self.cur_step) in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE):
                self.events.append(('backward', self.name_map[module], start, end))

    def __enter__(self):
        for module, name in self.name_map.items():
            self.handles.extend([
                module.register_forward_pre_hook(self._forward_pre_hook),
                module.register_forward_hook(self._forward_post_hook),
                module.register_full_backward_pre_hook(self._backward_pre_hook),
                module.register_full_backward_hook(self._backward_post_hook)
            ])
        return self
 
    def __exit__(self, type, value, traceback):
        for handle in self.handles:
            handle.remove()

    def step(self):
        self.cur_step += 1

    def summary(self):
        torch.cuda.synchronize()
        print("Summary:")
        for phase, module_name, start, end in self.events:
            duration = start.elapsed_time(end) * 1000
            print(f'Phase: {phase}, module_name: {module_name}, duration: {duration} μs')

    def to_perfetto(self, path="trace.json"):
        trace_events = []
        torch.cuda.synchronize()
        if self.events:
            last_end = self.events[-1][3]            
            origin = max(
                (start for _, _, start, _ in self.events),
                key=lambda start: start.elapsed_time(last_end),
            )
            for phase, module_name, start, end in self.events:
                trace_events.append({
                        "name": module_name,
                        "cat": phase,
                        "ph": "X",
                        "ts": origin.elapsed_time(start) * 1000,
                        "dur": start.elapsed_time(end) * 1000,
                        "pid": os.getpid(),
                        "tid": 1,
                })            

            with open(path, "w", encoding="utf-8") as file:
                json.dump({"traceEvents": trace_events}, file, ensure_ascii=False)

