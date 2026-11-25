"""Run the existing benchmark analysis with native MOM6 grid support.

All MOM6 adaptation lives in GenTS. The atmospheric analysis scripts and their
default behavior are unchanged. Native ocean axes are used without geographic
interpolation; DSSIM is undefined for singleton axes and thin sections.
"""

import argparse
import hashlib
import importlib
from pathlib import Path
import re
import sys

from gents.dimensions import LEVEL_DIMENSIONS
from gents.spatial_quality import normalize_mom6_grid


def configure_stats(script):
    """Install the MOM6 adapter in this process, including spawned workers."""
    script = Path(script).resolve()
    sys.path.insert(0, str(script.parent))
    stats = importlib.import_module(script.stem)
    if getattr(stats, '_mom6_configured', False):
        return stats
    original_parse = stats.parse_cesm_filename
    original_levels = stats.get_level_dimension
    original_load = stats.build_collection_data_array_unweighted
    original_resolve = stats.resolve_config
    stats._mom6_process_group = stats.process_analysis_group

    def parse_filename(path):
        match = re.search(r'\.mom6\.h\.(.+)\.([^.]+)\.(\d+(?:-\d+)?)\.nc$', Path(path).name)
        return match.groups() if match else original_parse(path)

    def level_dimension(field, level_dim=None):
        if level_dim is None:
            candidates = [name for name in LEVEL_DIMENSIONS if name in field.dims]
            if len(candidates) > 1:
                raise ValueError('Multiple vertical dimensions found; configure level_dim')
            if candidates:
                return candidates[0]
        return original_levels(field, level_dim)

    def load_fields(*args, **kwargs):
        return normalize_mom6_grid(original_load(*args, **kwargs))

    def resolve_config(*args, **kwargs):
        result = original_resolve(*args, **kwargs)
        if result.get('spatial_layout') != 'native_mom6' or result['regrid_to_latlon']:
            raise ValueError('MOM6 analysis requires spatial_layout: native_mom6 and regrid_to_latlon: false')
        result['_mom6_analysis_script'] = str(script)
        result['_mom6_adapter_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        return result

    stats.parse_cesm_filename = parse_filename
    stats.get_level_dimension = level_dimension
    stats.build_collection_data_array_unweighted = load_fields
    stats.resolve_config = resolve_config
    stats.process_analysis_group = process_analysis_group
    stats._mom6_configured = True
    return stats


def process_analysis_group(group, config, group_index, total_groups):
    """A module-level entrypoint keeps process spawning and checkpoints intact."""
    stats = configure_stats(config['_mom6_analysis_script'])
    return stats._mom6_process_group(group, config, group_index, total_groups)


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--analysis-script', type=Path, required=True)
    args, remainder = parser.parse_known_args(argv)
    stats = configure_stats(args.analysis_script)
    sys.argv = [str(args.analysis_script), *remainder]
    stats.main()


if __name__ == '__main__':
    main()
