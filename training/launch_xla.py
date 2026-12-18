"""
Adapatation of (pre-elastic) torch.distributed.launch for pytorch xla.

`torch.distributed.launch` is a module that spawns up multiple distributed
training processes on each of the training nodes.

"""


import sys
import subprocess
import importlib
import os
from argparse import ArgumentParser, REMAINDER
from typing import Optional, IO


def _set_missing_libtpu_flag(name, value):
    flags = os.environ.get('LIBTPU_INIT_ARGS', '').split()
    if not any(flag.lstrip('-').split('=', 1)[0] == name for flag in flags):
        flags.append(f'--{name}={value}')
    os.environ['LIBTPU_INIT_ARGS'] = ' '.join(flags)


def _apply_single_host_tpu_env():
    os.environ.setdefault('PJRT_DEVICE', 'TPU')
    os.environ['TPU_SKIP_MDS_QUERY'] = '1'
    os.environ['TPU_ACCELERATOR_TYPE'] = 'v4-64'
    os.environ['TPU_WORKER_HOSTNAMES'] = 'localhost'
    os.environ['TPU_WORKER_ID'] = '0'
    os.environ['TPU_PROCESS_BOUNDS'] = '2,2,1'
    os.environ['TPU_CHIPS_PER_PROCESS_BOUNDS'] = '1,1,1'
    os.environ['TPU_PROCESS_ADDRESSES'] = 'localhost:8476,localhost:8477,localhost:8478,localhost:8479'
    os.environ['ENABLE_RUNTIME_UPTIME_TELEMETRY'] = '0'
    _set_missing_libtpu_flag('enable_runtime_uptime_telemetry', 'false')
    os.environ.pop('LD_PRELOAD', None)


def _script_arg_index(args):
    for i, arg in enumerate(args):
        if not arg.startswith('-'):
            return i
    return len(args)


def _preparse_single_host_tpu():
    args = sys.argv[1:]
    if '--single-host' in args and args.index('--single-host') < _script_arg_index(args):
        _apply_single_host_tpu_env()


_preparse_single_host_tpu()


def parse_args():
    """
    Helper function parsing the command line options
    @retval ArgumentParser
    """
    parser = ArgumentParser(
        description="PyTorch distributed training launch helper utility"
                    "that will spawn up multiple distributed processes")

    # Optional arguments for the launch helper
    parser.add_argument(
        "--num-devices",
        type=int,
        default=None,
        help="Target number of PJRT devices. When >1 this sets <DEVICE>_NUM_DEVICES and lets PJRT spawn.")
    parser.add_argument(
        "--single-host",
        action='store_true',
        help="Run PJRT on only this TPU host by masking a multihost TPU pod before torch_xla initializes.")

    # positional
    parser.add_argument(
        "script", type=str,
        help="The full path to the single device training script to be launched"
             "in parallel, followed by all the arguments for the training script")

    # rest from the training program
    parser.add_argument('script_args', nargs=REMAINDER)
    return parser.parse_args()


def main():
    args = parse_args()

    if args.single_host:
        _apply_single_host_tpu_env()
    os.environ.setdefault('PJRT_DEVICE', 'TPU')
    import torch_xla.distributed.xla_multiprocessing as xmp

    # set PyTorch distributed related environmental variables
    # current_env = os.environ.copy()
    # current_env["MASTER_ADDR"] = args.master_addr
    # current_env["MASTER_PORT"] = str(args.master_port)
    # current_env["WORLD_SIZE"] = str(dist_world_size)
    # if 'OMP_NUM_THREADS' not in os.environ and args.nproc_per_node > 1:
    #    current_env["OMP_NUM_THREADS"] = str(1)

    script_abs = os.path.abspath(args.script)
    script_base, script_rel = os.path.split(script_abs)
    sys.path.append(script_base)
    mod = importlib.import_module(os.path.splitext(script_rel)[0])

    sys.argv = [args.script] + args.script_args

    nprocs = args.num_devices
    if nprocs is not None and nprocs not in (0, 1):
        pjrt_device = os.environ.get('PJRT_DEVICE', 'TPU').split('_')[0]
        env_var = f'{pjrt_device}_NUM_DEVICES'
        os.environ.setdefault(env_var, str(nprocs))
        nprocs = None
    elif nprocs == 0:
        nprocs = None

    xmp.spawn(mod._mp_entry, args=(), nprocs=nprocs)


if __name__ == "__main__":
    main()
