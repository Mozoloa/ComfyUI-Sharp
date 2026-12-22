"""Independent Morton path for ComfyUI-Sharp arrays, no model changes."""
from pathlib import Path
import os
import ctypes as ct
import numpy as np
root=Path(__file__).parent
native=ct.CDLL(str(root/('lean32.dll' if os.name=='nt' else 'liblean32.so')))
ptr=ct.c_void_p
native.morton.argtypes=[ct.c_uint32]+[ptr]*7
native.emit_all.argtypes=[ct.c_uint32]+[ptr]*8+[ct.c_uint32]
native.emit_all.restype=None

def arrays_to_body(arrays,threads=4):
    p,s,q,c,a=map(np.ascontiguousarray,arrays)
    n=len(p)
    if not all(v.dtype==np.float32 and v.flags.c_contiguous and v.shape==(n,k)
               for v,k in zip([p,s,q,c],[3,3,4,3])): raise ValueError("Invalid SHARP layout")
    if a.dtype!=np.float32 or a.size!=n or n>4000000 or not 1<=threads<=8: raise ValueError("Invalid SHARP size")
    ids=np.empty(n,np.uint32)
    codes=np.empty_like(ids)
    data=[v.ctypes.data for v in (p,s,q,c)]
    count=native.morton(n,*data,a.ctypes.data,ids.ctypes.data,codes.ctypes.data)
    if count==0: raise ValueError('empty frame')
    order=ids[np.argsort(codes[:count])]
    op=np.clip(a,1e-7,1-1e-7)
    alpha=((1./(1.+np.exp(-np.log(op/(1.-op)))))*255.+.5).astype(np.uint8)
    chunks=(count+255)//256
    payload=np.empty(chunks*72+count*16,np.uint8)
    native.emit_all(count,*data,alpha.ctypes.data,order.ctypes.data,payload.ctypes.data,
                    payload.ctypes.data+chunks*72,threads)
    return payload,order

native.compact.argtypes=[ptr,ct.c_uint32,ct.c_uint32,ptr]
native.compact.restype=ct.c_uint32

def encode(arrays,header,static=False):
    payload,order=arrays_to_body(arrays)
    n=len(order)
    chunks=(n+255)//256
    h=header(chunks,n)
    if len(h) % 4 or len(h) > 8192:
        raise ValueError('Invalid Lean PLY prefix')
    # Worst case for 256 values: 128 bits per value plus 8 group headers.
    dest=ct.create_string_buffer(16+chunks*(32+72+4352)+len(h)+48)
    count=native.compact(b"".join([h,payload]),n,len(h),dest)
    packet=b"L32\x01"+dest[:count]
    if not static:
        return packet,n
    # A custom PLY element, with the original camera comment visible to EMS.
    prefix=h[:h.index(b"element chunk ")]
    wrapper=prefix+b"comment EMS_lean32 1\n"+f"element lean32 {len(packet)}\nproperty uchar data\n".encode()
    return wrapper+b"end_header\n"+packet,n
