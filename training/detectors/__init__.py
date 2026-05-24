import importlib
import os
import sys

current_file_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(current_file_path))
project_root_dir = os.path.dirname(parent_dir)
sys.path.append(parent_dir)
sys.path.append(project_root_dir)

from metrics.registry import DETECTOR as _DETECTOR


_DETECTOR_MODULES = {
    'altfreezing': 'altfreezing_detector',
    'capsule_net': 'capsule_net_detector',
    'clip': 'clip_detector',
    'core': 'core_detector',
    'efficientnetb4': 'efficientnetb4_detector',
    'effort': 'effort_detector',
    'f3net': 'f3net_detector',
    'facexray': 'facexray_detector',
    'ffd': 'ffd_detector',
    'ftcn': 'ftcn_detector',
    'fwa': 'fwa_detector',
    'i3d': 'i3d_detector',
    'iid': 'iid_detector',
    'lrl': 'lrl_detector',
    'lsda': 'lsda_detector',
    'meso4': 'meso4_detector',
    'meso4Inception': 'meso4Inception_detector',
    'multi_attention': 'multi_attention_detector',
    'pcl_xception': 'pcl_xception_detector',
    'recce': 'recce_detector',
    'resnet34': 'resnet34_detector',
    'rfm': 'rfm_detector',
    'sbi': 'sbi_detector',
    'sia': 'sia_detector',
    'sladd': 'sladd_detector',
    'spsl': 'spsl_detector',
    'srm': 'srm_detector',
    'sta_clip': 'sta_detector',
    'stil': 'stil_detector',
    'tall': 'tall_detector',
    'time_transformer': 'timesformer_detector',
    'timesformer': 'timesformer_detector',
    'ucf': 'ucf_detector',
    'uia_vit': 'uia_vit_detector',
    'videomae': 'videomae_detector',
    'xception': 'xception_detector',
    'xclip': 'xclip_detector',
}


class LazyDetectorRegistry:
    def __init__(self, registry, module_map):
        self.registry = registry
        self.module_map = module_map
        self.loaded_modules = set()
        self.data = registry.data

    def register_module(self, module_name=None):
        return self.registry.register_module(module_name)

    def __getitem__(self, key):
        if key not in self.registry.data:
            self._load_detector(key)
        return self.registry[key]

    def __contains__(self, key):
        if key not in self.registry.data and key in self.module_map:
            self._load_detector(key)
        return key in self.registry.data

    def _load_detector(self, key):
        module_name = self.module_map.get(key)
        if module_name is None:
            available = ', '.join(sorted(self.module_map))
            raise KeyError(f'Unknown detector "{key}". Available detectors: {available}')
        if module_name in self.loaded_modules:
            return
        importlib.import_module(f'{__name__}.{module_name}')
        self.loaded_modules.add(module_name)


DETECTOR = LazyDetectorRegistry(_DETECTOR, _DETECTOR_MODULES)
