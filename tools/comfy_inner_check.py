"""Run INSIDE a ComfyUI environment: python comfy_inner_check.py <comfy_dir> <custom_node_dir> <workflow.json>...

Imports ComfyUI on the CPU (no GPU, no model loading) and checks every workflow node's class and input names
against the real INPUT_TYPES definitions. Prints JSON: {"errors": [...]}.
"""
import asyncio
import importlib.util
import json
import os
import sys

comfy_dir, custom_dir, *workflows = sys.argv[1:]
os.chdir(comfy_dir)
sys.path.insert(0, comfy_dir)
sys.argv = ["main.py", "--cpu"]

import nodes  # noqa: E402

asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))

spec = importlib.util.spec_from_file_location("auto_split_3view", os.path.join(custom_dir, "auto_split_3view", "__init__.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
nodes.NODE_CLASS_MAPPINGS.update(mod.NODE_CLASS_MAPPINGS)

FILE_KEYS = {"unet_name", "ckpt_name", "clip_name", "vae_name", "control_net_name", "name", "bg_removal_name", "image"}
errors = []
for path in workflows:
    wf = json.load(open(path, encoding="utf-8"))
    label = os.path.basename(path)
    for nid, node in wf.items():
        cls = nodes.NODE_CLASS_MAPPINGS.get(node["class_type"])
        if cls is None:
            errors.append(f"{label} node {nid}: class {node['class_type']} is not registered")
            continue
        spec_inputs = cls.INPUT_TYPES()
        required = spec_inputs.get("required", {})
        optional = spec_inputs.get("optional", {})
        allowed = {**required, **optional}
        for key, value in node["inputs"].items():
            if key not in allowed:
                # Known harmless extras kept for compatibility with the original workflow.
                if (node["class_type"], key) in {("SaveGLB", "image"), ("LoadImage", "upload")}:
                    continue
                errors.append(f"{label} node {nid} ({node['class_type']}): unexpected input {key!r}")
                continue
            kind = allowed[key][0]
            if isinstance(kind, list) and key not in FILE_KEYS and not isinstance(value, list) and value not in kind:
                errors.append(f"{label} node {nid}.{key}: {value!r} not in {kind}")
        for key in required:
            if key not in node["inputs"]:
                errors.append(f"{label} node {nid} ({node['class_type']}): missing required input {key!r}")
print(json.dumps({"errors": errors}))
