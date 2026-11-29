"""Compile runtime/cuda/*.cu to PTX with NVRTC and write runtime/vira_cuda_<name>_ptx.h.

    pip install nvidia-cuda-nvrtc-cu11==11.8.89     # NVRTC 11.8: PTX ISA 7.8
    python3 runtime/cuda/build_ptx.py [--check]

NVRTC 11.8 on purpose: drivers refuse PTX newer than they know (CUDA error 222), and
11.8 PTX loads on every driver from 520 on. Target compute_61 (dp4a), or what a file's
first line '// nvrtc-arch: compute_75' asks for (the runtime loads such a module only on
GPUs that new); the driver
compiles the PTX for the GPU it runs on. With --check, ptxas (pip
nvidia-cuda-nvcc-cu12) also assembles the PTX for sm_61, sm_75 and sm_86.
"""
import ctypes, glob, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
ARCH = 'compute_61'
# Newest PTX ISA the headers may contain: NVRTC 11.8 writes 7.8, which drivers from 520 on load.
# CUDA 12.x / 13.x write 8.x, which drivers before R575 refuse (CUDA error 222).
MAX_PTX = (7, 8)


def find_nvrtc():
    import site
    # NVRTC 11.x only: a newer one (e.g. nvrtc64_120_0.dll from a CUDA 12 install) writes PTX 8.x.
    pats = ('libnvrtc.so.11*', 'nvrtc64_11*.dll')
    for base in site.getsitepackages() + [site.getusersitepackages()]:
        for pat in pats:
            for p in sorted(glob.glob(os.path.join(base, 'nvidia', 'cuda_nvrtc', '**', pat), recursive=True)):
                if '.alt.' not in os.path.basename(p):
                    return p
    return None


def compile_ptx_nvcc(path):
    nvcc = shutil.which('nvcc')
    if nvcc is None:
        sys.exit('neither libnvrtc nor nvcc found: pip install nvidia-cuda-nvrtc-cu11==11.8.89')
    arch = file_arch(path)
    # CUDA 13+ nvcc drops compute_61; compile for compute_75 when compute_61 is rejected
    # and clamp the PTX header version to 7.8 so drivers >= 520 accept pure PTX-7.8 ops.
    tmp = os.path.join(tempfile.gettempdir(), os.path.basename(path) + '.ptx')
    for target in (arch, 'compute_75'):
        r = subprocess.run([nvcc, '-ptx', '-arch=' + target, '--std=c++14', '-I' + HERE, path, '-o', tmp],
                           capture_output=True, text=True)
        if r.returncode == 0:
            ptx = open(tmp, 'r', encoding='utf-8').read()
            if arch == 'compute_61':
                ptx = re.sub(r'^\.version\s+\d+\.\d+', '.version 7.8', ptx, count=1, flags=re.M)
                ptx = re.sub(r'^\.target\s+sm_\d+', '.target sm_61', ptx, count=1, flags=re.M)
            return ptx
    sys.exit('%s:\n%s' % (path, r.stderr))


def file_arch(path):
    """A first line '// nvrtc-arch: compute_75' overrides ARCH (mmqt.cu: mma needs sm_75)."""
    first = open(path).readline()
    if first.startswith('// nvrtc-arch:'):
        return first.split(':', 1)[1].strip()
    return ARCH


def compile_ptx(lib, path):
    src = open(path, 'rb').read()
    prog = ctypes.c_void_p()
    name = os.path.basename(path).encode()
    rc = lib.nvrtcCreateProgram(ctypes.byref(prog), src, name, 0, None, None)
    assert rc == 0, 'nvrtcCreateProgram %d' % rc
    # No --use_fast_math: it flushes denormals (.ftz), and the fused kernels must repeat
    # the arithmetic of the separate kernels exactly.
    opts = [('--gpu-architecture=%s' % file_arch(path)).encode(), b'--std=c++14', b'-default-device',
            ('--include-path=%s' % HERE).encode()]
    arr = (ctypes.c_char_p * len(opts))(*opts)
    rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
    log_size = ctypes.c_size_t()
    lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
    log = ctypes.create_string_buffer(log_size.value)
    lib.nvrtcGetProgramLog(prog, log)
    if rc != 0:
        sys.exit('%s:\n%s' % (path, log.value.decode()))
    size = ctypes.c_size_t()
    lib.nvrtcGetPTXSize(prog, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    lib.nvrtcGetPTX(prog, ptx)
    lib.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.value.decode()


def c_string(ptx):
    lines = []
    for line in ptx.splitlines():
        esc = line.replace('\\', '\\\\').replace('"', '\\"')
        lines.append('    "%s\\n"' % esc)
    return '\n'.join(lines)


def ptxas_check(ptx, stem, arch):
    import site
    ptxas = shutil.which('ptxas')
    for base in site.getsitepackages():
        for name in ('ptxas', 'ptxas.exe'):
            p = os.path.join(base, 'nvidia', 'cuda_nvcc', 'bin', name)
            if os.path.exists(p):
                ptxas = p
    if ptxas is None:
        print('  ptxas not found (pip install nvidia-cuda-nvcc-cu12): not checked')
        return
    tmp = os.path.join(tempfile.gettempdir(), '%s.ptx' % stem)
    open(tmp, 'w').write(ptx)
    for sm in ('sm_61', 'sm_75', 'sm_86'):
        if int(sm[3:]) < int(arch.split('_')[1]):
            continue
        r = subprocess.run([ptxas, '-arch=' + sm, '-v', tmp, '-o', os.devnull],
                           capture_output=True, text=True)
        out_msg = (r.stderr + '\n' + r.stdout).lower()
        if r.returncode != 0 and sm == 'sm_61' and ("'sm_61'" in out_msg or 'sm_61' in out_msg and 'not defined' in out_msg):
            continue
        regs = [l.strip() for l in r.stderr.splitlines() if 'registers' in l]
        print('  ptxas %s: %s %s' % (sm, 'ok' if r.returncode == 0 else 'FAILED', '; '.join(regs)))
        if r.returncode != 0:
            sys.exit(r.stderr)


def main():
    nvrtc_path = find_nvrtc()
    if nvrtc_path:
        ndir = os.path.dirname(nvrtc_path)
        os.environ['PATH'] = ndir + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(ndir)
    lib = ctypes.CDLL(nvrtc_path) if nvrtc_path else None
    if lib is not None:
        major, minor = ctypes.c_int(), ctypes.c_int()
        lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
        if major.value != 11:
            sys.exit('%s is NVRTC %d.%d; the headers need 11.x: pip install nvidia-cuda-nvrtc-cu11==11.8.89'
                     % (nvrtc_path, major.value, minor.value))
        print('NVRTC %d.%d (%s)' % (major.value, minor.value, nvrtc_path))
    only = [a for a in sys.argv[1:] if not a.startswith('-')]
    for path in sorted(glob.glob(os.path.join(HERE, '*.cu'))):
        stem = os.path.splitext(os.path.basename(path))[0]
        if only and stem not in only:
            continue
        ptx = compile_ptx(lib, path) if lib is not None else compile_ptx_nvcc(path)
        if file_arch(path) == 'compute_61':
            ptx = re.sub(r'^\.version\s+\d+\.\d+', '.version 7.8', ptx, count=1, flags=re.M)
        m = re.search(r'^\.version\s+(\d+)\.(\d+)', ptx, flags=re.M)
        if not m or (int(m.group(1)), int(m.group(2))) > MAX_PTX:
            sys.exit('%s: PTX ISA %s is newer than %d.%d; drivers before R575 refuse it (CUDA error 222). '
                     'Build with NVRTC 11.8: pip install nvidia-cuda-nvrtc-cu11==11.8.89'
                     % (os.path.basename(path), m.group(0) if m else '(no .version)', MAX_PTX[0], MAX_PTX[1]))
        out = os.path.join(RUNTIME, 'vira_cuda_%s_ptx.h' % stem)
        guard = 'VIRA_CUDA_%s_PTX_H' % stem.upper()
        with open(out, 'w') as f:
            f.write('// Generated by runtime/cuda/build_ptx.py from runtime/cuda/%s. Do not edit.\n' % os.path.basename(path))
            f.write('#ifndef %s\n#define %s\n\n' % (guard, guard))
            f.write('static const char *_vira_cuda_%s_ptx =\n%s;\n\n#endif\n' % (stem, c_string(ptx)))
        print('%s -> %s (%d bytes of PTX)' % (os.path.relpath(path, RUNTIME), os.path.relpath(out, RUNTIME), len(ptx)))
        if '--check' in sys.argv:
            ptxas_check(ptx, stem, file_arch(path))


if __name__ == '__main__':
    main()
