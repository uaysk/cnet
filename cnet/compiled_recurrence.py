"""Compile and bind the adopted FP32 SM61 recurrence with caller-provided artifacts."""

import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from mamba3_p40 import Mamba3SISO


SOURCE = Path(__file__).resolve().parents[1] / 'mamba3_p40'
SCHEMA = 'cnet-scoped-mamba-siso-sm61-v1'
PARAMETERS = 18
SCRATCH_PARAMETERS = 2
MAX_BINARY_BYTES = 256*1024


def gpu_call(api, name, *values):
    code = getattr(api,name)(*values)
    if code:
        error = C.c_char_p()
        api.cuGetErrorName(code,C.byref(error))
        raise RuntimeError(f'{name} returned {code} {error.value}')


def identity(data):
    return sha256(data).hexdigest()


def sources():
    return {name:identity((SOURCE/name).read_bytes()) for name in ('pascal.py','siso.py')}


def bind(receiver, launch):
    if receiver.graph is not None or receiver.previous is not None:
        raise ValueError('compiled recurrence must be bound before the first prediction')
    mixers = [module for row in receiver.layers for module in row.model.modules()
              if isinstance(module,Mamba3SISO) and module.step_backend=='triton']
    if len(mixers)!=3 or any(module.dp4a_state_products for module in mixers):
        raise ValueError('unexpected frozen FP32 recurrence arms')
    for mixer in mixers:
        mixer._compiled_recurrent_launcher = launch


def specialization(grid, arguments, geometry, warps):
    if (len(arguments)!=PARAMETERS or len(geometry)!=13 or geometry[-2] or geometry[-1] or warps!=4
            or grid!=70*geometry[0] or any(tensor.device.type!='cuda' or tensor.dtype!=torch.float32
                    or not tensor.is_contiguous() or tensor.data_ptr()%16 for tensor in arguments)):
        raise ValueError('unsupported scoped SM61 recurrence specialization')
    return json.dumps((grid,geometry,warps),separators=(',',':'),allow_nan=False)


class RecordKernel:
    def __init__(self):
        from mamba3_p40.pascal import recurrent_step

        self.triton = recurrent_step
        self.variants = {}

    def __call__(self,grid,arguments,geometry,warps):
        key = specialization(grid,arguments,geometry,warps)
        kernel = self.triton[(grid,)](*arguments,*geometry,num_warps=warps,enable_fp_fusion=False)
        if key in self.variants and self.variants[key][0] is kernel:
            return
        metadata = kernel.metadata
        binary = kernel.asm['cubin']
        header = kernel.asm['ptx'].partition('.visible .entry recurrent_step(')[2].partition(')')[0]
        if (metadata.target.backend!='cuda' or metadata.target.arch!=61 or metadata.target.warp_size!=32
                or metadata.num_warps!=warps or metadata.num_ctas!=1 or metadata.enable_fp_fusion
                or metadata.global_scratch_size or metadata.profile_scratch_size
                or not 0<=metadata.shared<=1024 or not 0<len(binary)<=MAX_BINARY_BYTES
                or len(re.findall(r'\.param \.u64 \.ptr ',header))!=PARAMETERS+SCRATCH_PARAMETERS):
            raise ValueError('Triton kernel does not have the frozen runtime ABI')
        entry = dict(sha256=identity(binary),shared_bytes=metadata.shared,byte_count=len(binary))
        if key in self.variants and self.variants[key][1]!=entry:
            raise ValueError('multiple cubins observed for a single frozen specialization')
        self.variants[key] = (kernel,entry,binary)

    def publish(self,path,pack_sha256):
        if not 1<=len(self.variants)<=3:
            raise ValueError('unexpected scoped Triton specialization count')
        path.mkdir()
        for _,entry,binary in self.variants.values():
            (path/(entry['sha256']+'.cubin')).write_bytes(binary)
        data = dict(schema=SCHEMA,pack_sha256=pack_sha256,source_sha256=sources(),
                    variants={key:entry for key,(_,entry,_) in self.variants.items()})
        manifest = (json.dumps(data,indent=2,sort_keys=True)+'\n').encode()
        (path/'manifest.json').write_bytes(manifest)
        return identity(manifest)


class DriverKernels:
    def __init__(self,path,expected,pack_sha256):
        with (path/'manifest.json').open('rb') as stream:
            raw = stream.read(8193)
        if len(raw)>8192 or identity(raw)!=expected:
            raise ValueError('compiled recurrence manifest digest changed')
        manifest = json.loads(raw)
        if (manifest['schema']!=SCHEMA or manifest['pack_sha256']!=pack_sha256
                or manifest['source_sha256']!=sources() or not 1<=len(manifest['variants'])<=3
                or torch.cuda.get_device_capability()!=(6,1)):
            raise ValueError('compiled recurrence does not match the frozen scoped pack')
        cuda = C.CDLL('libcuda.so.1')
        cuda.cuModuleLoadData.argtypes = [C.POINTER(C.c_void_p),C.c_void_p]
        cuda.cuModuleGetFunction.argtypes = [C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        cuda.cuLaunchKernel.argtypes = [C.c_void_p,*([C.c_uint]*7),C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]
        self.cuda,self.call = cuda,gpu_call
        self.functions = {}
        for key,entry in manifest['variants'].items():
            digest = entry['sha256']
            if not re.fullmatch(r'[0-9a-f]{64}',digest) or not 0<=entry['shared_bytes']<=1024:
                raise ValueError('unrecognized cubin identity or shared memory extent')
            with (path/(digest+'.cubin')).open('rb') as stream:
                binary = stream.read(MAX_BINARY_BYTES+1)
            if not 0<len(binary)<=MAX_BINARY_BYTES or len(binary)!=entry['byte_count'] or identity(binary)!=digest:
                raise ValueError('compiled recurrence cubin digest changed')
            module,kernel = C.c_void_p(),C.c_void_p()
            image = C.create_string_buffer(binary)
            gpu_call(cuda,'cuModuleLoadData',C.byref(module),image)
            gpu_call(cuda,'cuModuleGetFunction',C.byref(kernel),module,b'recurrent_step')
            self.functions[key] = module,kernel,entry['shared_bytes']

    def __call__(self,grid,arguments,geometry,warps):
        key = specialization(grid,arguments,geometry,warps)
        if key not in self.functions:
            raise ValueError('recurrence specialization was not recorded for this scoped package')
        _,kernel,shared = self.functions[key]
        count = PARAMETERS+SCRATCH_PARAMETERS
        values = (C.c_uint64*count)(*(tensor.data_ptr() for tensor in arguments),0,0)
        address = C.addressof(values)
        params = (C.c_void_p*count)(*(address+C.sizeof(C.c_uint64)*index for index in range(count)))
        stream = torch.cuda.current_stream(arguments[0].device).cuda_stream
        self.call(self.cuda,'cuLaunchKernel',kernel,grid,1,1,warps*32,1,1,shared,stream,params,None)
