"""One supervised resource measurement using frozen, non-heldout inputs."""
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image

from .common import OUTPUT, read, write, view_folder, runtime_path, load_regions
from .runner import COMMON_PROMPT, image_inputs


def main():
    import torch
    from .models import QwenRelationAdapter

    dest = OUTPUT / 'memory-measurement-20261018.json'
    result = dict(started_at=time.time(), pid=os.getpid(), measurements=[],
                  note='Resource probe only; predictions are not used for selection or evaluation.')
    free, total = torch.cuda.mem_get_info()
    # Leave space for CUDA allocations outside the PyTorch allocator. This caps
    # only this process and never reserves memory or changes other processes.
    limit = free - 512 * 1024**2
    torch.cuda.set_per_process_memory_fraction(limit / total)
    result.update(free_after_cuda_init_mib=free / 1024**2,
                  allocator_limit_mib=limit / 1024**2)

    def snapshot(label, **extra):
        torch.cuda.synchronize()
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                               '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
        own = next((float(line.split(',')[1]) for line in apps.splitlines()
                    if line.split(',')[0].strip() == str(os.getpid())), None)
        result['measurements'].append(dict(label=label, allocated_mib=torch.cuda.memory_allocated()/1024**2,
            reserved_mib=torch.cuda.memory_reserved()/1024**2,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,
            process_mib=own, free_mib=torch.cuda.mem_get_info()[0]/1024**2, **extra))
        write(dest, result)
        print(json.dumps(result['measurements'][-1]), flush=True)

    model = None
    try:
        snapshot('before_load')
        model = QwenRelationAdapter(max_new_tokens=1024)
        snapshot('loaded', parameter_bytes=sum(p.numel()*p.element_size() for p in model.model.parameters()))
        sources = read(OUTPUT/'sources.json')['sources']
        selected = []
        seen = set()
        largest = None
        # Select solely by scene order and input dimensions, with no GT or scores.
        for source in sources:
            for view in source['views']:
                folder = view_folder(OUTPUT, 'bootstrap', source['uid'], view)
                meta = read(folder/'regions.json')
                if not meta.get('regions') or meta.get('anchor_xy') is None:
                    continue
                key = source['scene_id']
                record = (source, view)
                if key not in seen:
                    selected.append(record)
                    seen.add(key)
                boxes = [r['box_xyxy'] for r in meta['regions']]
                size = max((b[2]-b[0])*(b[3]-b[1]) for b in boxes)
                if largest is None or size > largest[0]:
                    largest = (size, record)
        if largest and largest[1] not in selected:
            selected.append(largest[1])
        for source, view in selected:
            meta, masks = load_regions(view_folder(OUTPUT, 'bootstrap', source['uid'], view))
            rgb = np.asarray(Image.open(runtime_path(meta['image_path'])).convert('RGB'))
            prompt = COMMON_PROMPT + '\nImage width,height: ' + str([rgb.shape[1], rgb.shape[0]])
            prompt += '\nRegions: ' + json.dumps([{k:r[k] for k in ('region_id','box_xyxy')} for r in meta['regions']])
            images = image_inputs(rgb, masks, meta['regions'], meta['anchor_xy'],
                                  masks[np.argmax([r.get('score',0) for r in meta['regions']])])
            torch.cuda.reset_peak_memory_stats()
            result['current_input'] = dict(source_uid=source['uid'], camera_uid=view,
                                          image_sizes=[list(im.size) for im in images])
            write(dest, result)
            output = model.infer_json(images, prompt)
            snapshot('inference', **result['current_input'], input_tokens=output['input_tokens'],
                     output_tokens=output['output_tokens'], elapsed_seconds=output['elapsed_seconds'],
                     status=output['status'])
        # Diagnostic only: exercise the already configured 1024-token maximum,
        # even if the model would normally stop earlier. Never save as prediction.
        model.generation_config.min_new_tokens = model.max_new_tokens
        torch.cuda.reset_peak_memory_stats()
        output = model.infer_json(images, prompt)
        snapshot('maximum_output_budget', **result['current_input'], input_tokens=output['input_tokens'],
                 output_tokens=output['output_tokens'], elapsed_seconds=output['elapsed_seconds'],
                 diagnostic_only=True)
        result['status'] = 'complete'
    except Exception as error:
        result.update(status='failed', error=repr(error))
        snapshot('failure')
        raise
    finally:
        result['finished_at'] = time.time()
        write(dest, result)
        if model is not None:
            model.close()


if __name__ == '__main__':
    main()
