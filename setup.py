from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

def get_extensions():
    extensions = []
    
    source_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(source_dir, 'torch_bindings')
    kernel_dir = os.path.join(source_dir, 'kernels')
    
    sources = [
        'torch_bindings/bindings.cpp',
        'kernels/flash_attention.cu',
        'kernels/flash_attention_varlen.cu',
        'kernels/linear_fused.cu',
        'kernels/normalization.cu',
        'kernels/positional_encoding.cu',
        'kernels/activation.cu',
        'kernels/kv_cache.cu',
        'kernels/common.cu',
    ]
    
    extension = CUDAExtension(
        name='kernel_lib._C',
        sources=[os.path.join(source_dir, s) for s in sources],
        include_dirs=[source_dir],
        library_dirs=[],
        libraries=[],
        extra_compile_args={
            'cxx': ['-O3', '-Wall'],
            'nvcc': [
                '-O3',
                '--use_fast_math',
                '-lineinfo',
                '-gencode=arch=compute_80,code=sm_80',
                '-gencode=arch=compute_86,code=sm_86',
                '-gencode=arch=compute_89,code=sm_89',
                '-gencode=arch=compute_90,code=sm_90',
                '-gencode=arch=compute_90a,code=sm_90a',
                '-gencode=arch=compute_110,code=sm_110',
                '-gencode=arch=compute_120,code=sm_120',
            ]
        }
    )
    extensions.append(extension)
    return extensions

setup(
    name='kernel_lib',
    version='0.1.0',
    description='CUDA-accelerated operators for LLM inference and training',
    author='LLM Team',
    python_requires='>=3.8',
    packages=find_packages(),
    ext_modules=get_extensions(),
    cmdclass={
        'build_ext': BuildExtension
    },
    install_requires=[
        'torch>=2.0.0',
        'numpy>=1.20.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-benchmark>=4.0.0',
        ]
    },
    zip_safe=False,
)
