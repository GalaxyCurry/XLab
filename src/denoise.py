import ctypes
import os
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

try:
    import torch
except ImportError:
    torch = None


_FLOAT_ARRAY = ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")


class Denoise:
    """Load the standalone GPU denoising library built from this directory.

    Build it with ``cmake -S . -B build-gpu`` and
    ``cmake --build build-gpu --target denoise_gpu --config Release``.
    """

    def __init__(self, lib_dir=None, backend="gpu", gpu_index=0):
        if backend != "gpu":
            raise ValueError("Only the 'gpu' backend is supported")
        self.lib_dir = Path(lib_dir) if lib_dir else Path(__file__).resolve().parent
        self.backend = backend
        self.gpu_index = int(gpu_index)
        self._libraries = {}
        self._dll_directories = []

    def _library(self, backend):
        library = self._libraries.get(backend)
        if library is not None:
            return library
        extension = ".dll" if os.name == "nt" else (".dylib" if os.name == "darwin" else ".so")
        name = "denoise_" + backend + extension
        names = [name, "lib" + name]
        candidates = [self.lib_dir / candidate for candidate in names]
        for build_root in (self.lib_dir, self.lib_dir / "denoise"):
            for candidate in names:
                candidates.extend(build_root.glob("build*/bin/" + candidate))
                candidates.extend(build_root.glob("build*/bin/*/" + candidate))
                candidates.extend(build_root.glob("build*/lib/" + candidate))
                candidates.extend(build_root.glob("build*/lib/*/" + candidate))
                candidates.append(build_root / "build" / "bin" / candidate)
                candidates.append(build_root / "build" / "lib" / candidate)
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            path = candidates[0]
        if not path.is_file():
            raise FileNotFoundError(
                "Denoising library not found: {}. Build it with CMake first.".format(path)
            )
        if backend == "gpu" and os.name == "nt":
            cuda_path = os.environ.get("CUDA_PATH")
            cuda_bin = Path(cuda_path) / "bin" if cuda_path else None
            if cuda_bin is None or not any(cuda_bin.glob("cudart64_*.dll")):
                cuda_bin = next(
                    (Path(directory) for directory in os.environ.get("PATH", "").split(os.pathsep)
                     if any(Path(directory).glob("cudart64_*.dll"))),
                    None,
                )
            if cuda_bin is not None:
                self._dll_directories.append(os.add_dll_directory(str(cuda_bin)))
        library = ctypes.CDLL(str(path))
        self._libraries[backend] = library
        return library

    def _backend_for(self, data):
        return self.backend

    @staticmethod
    def _volume(data, backend):
        is_tensor = torch is not None and isinstance(data, torch.Tensor)
        if is_tensor:
            if data.dtype != torch.float32:
                raise TypeError("Input tensors must have dtype torch.float32")
            if data.ndim not in (2, 3):
                raise ValueError("Input must be a 2D or 3D array")
            if not data.is_contiguous():
                raise ValueError("Input tensors must be contiguous")
            if backend == "gpu" and not data.is_cuda:
                pointer = ctypes.c_void_p(data.data_ptr())
                working = data
                data_on_cpu = True
                copy_back = None
            elif backend == "gpu":
                pointer = ctypes.c_void_p(data.data_ptr())
                working = data
                data_on_cpu = False
                copy_back = None
            elif not data.is_cuda:
                working = data.detach().numpy()
                pointer = working
                data_on_cpu = True
                copy_back = None
            else:
                working = data.detach().cpu().contiguous().numpy()
                pointer = working
                data_on_cpu = True

                def copy_back():
                    with torch.no_grad():
                        data.copy_(torch.from_numpy(working).to(data.device))
        else:
            if not isinstance(data, np.ndarray):
                raise TypeError("Input must be a NumPy array or torch tensor")
            if data.dtype != np.float32:
                raise TypeError("Input arrays must have dtype numpy.float32")
            if data.ndim not in (2, 3):
                raise ValueError("Input must be a 2D or 3D array")
            if not data.flags.c_contiguous:
                raise ValueError("Input arrays must be C-contiguous")
            working = data
            pointer = working
            data_on_cpu = True
            copy_back = None

        shape = tuple(data.shape)
        if len(shape) == 2:
            n1, n2, n3 = 1, shape[0], shape[1]
        else:
            n1, n2, n3 = shape
        pointer_type = ctypes.c_void_p if is_tensor and backend == "gpu" else _FLOAT_ARRAY
        return working, pointer, pointer_type, (n1, n2, n3), data_on_cpu, copy_back

    def _call(self, name, data, values, value_types, extra_arrays=(),
              extra_arrays_after_values=False):
        backend = self._backend_for(data)
        library = self._library(backend)
        working, pointer, pointer_type, dims, data_on_cpu, copy_back = self._volume(data, backend)

        if backend == "gpu":
            library.denoiseSetGPU.argtypes = [ctypes.c_int]
            library.denoiseSetGPU.restype = ctypes.c_bool
            gpu_index = self.gpu_index
            if torch is not None and isinstance(data, torch.Tensor) and data.is_cuda:
                gpu_index = data.device.index
                if gpu_index is None:
                    gpu_index = torch.cuda.current_device()
            if not library.denoiseSetGPU(gpu_index):
                raise RuntimeError("Could not select GPU {}".format(gpu_index))

        extra_args = []
        extra_types = []
        for array in extra_arrays:
            if torch is not None and isinstance(array, torch.Tensor):
                if array.dtype != torch.float32 or not array.is_contiguous():
                    raise ValueError("Additional tensors must be contiguous float32 tensors")
                if backend == "gpu" or not array.is_cuda:
                    extra_args.append(ctypes.c_void_p(array.data_ptr()))
                    extra_types.append(ctypes.c_void_p)
                else:
                    array = array.detach().cpu().contiguous().numpy()
            if isinstance(array, np.ndarray):
                if array.dtype != np.float32:
                    raise TypeError("Additional arrays must have dtype numpy.float32")
                if not array.flags.c_contiguous:
                    raise ValueError("Additional arrays must be C-contiguous")
                extra_args.append(array)
                extra_types.append(_FLOAT_ARRAY)
            elif not (torch is not None and isinstance(array, torch.Tensor)
                      and backend == "gpu"):
                raise TypeError("Additional arrays must be NumPy arrays or torch tensors")

        function = getattr(library, name)
        argument_types = [pointer_type, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        if extra_arrays_after_values:
            argument_types.extend(value_types)
            argument_types.extend(extra_types)
        else:
            argument_types.extend(extra_types)
            argument_types.extend(value_types)
        argument_types.append(ctypes.c_bool)
        function.argtypes = argument_types
        function.restype = ctypes.c_bool
        if extra_arrays_after_values:
            succeeded = function(pointer, *dims, *values, *extra_args, data_on_cpu)
        else:
            succeeded = function(pointer, *dims, *extra_args, *values, data_on_cpu)
        if copy_back is not None:
            copy_back()
        return succeeded, working

    def BlurFilter(self, f, FWHM=2.0):
        return BlurFilter(self, f, FWHM)

    def MeanFilter(self, f, windowRadius=1):
        return MeanFilter(self, f, windowRadius)

    def PriorBilateralFilter(self, f, spatialFWHM, intensityFWHM, prior=None):
        return PriorBilateralFilter(self, f, spatialFWHM, intensityFWHM, prior)

    def BilateralFilter(self, f, spatialFWHM, intensityFWHM, scale=1.0):
        return BilateralFilter(self, f, spatialFWHM, intensityFWHM, scale)

    def GuidedFilter(self, f, r, epsilon, numIter=1):
        return GuidedFilter(self, f, r, epsilon, numIter)

    def dictionaryDenoising(self, f, dictionary, epsilon, sparsityThreshold):
        return dictionaryDenoising(self, f, dictionary, epsilon, sparsityThreshold)

    def TV_denoise(self, f, delta, beta, numIter, p=1.2, meanOverFirstDim=False):
        return TV_denoise(self, f, delta, beta, numIter, p, meanOverFirstDim)


def BlurFilter(self, f, FWHM=2.0):
    succeeded, _ = self._call(
        "BlurFilter", f, [float(FWHM)], [ctypes.c_float]
    )
    return succeeded


def MeanFilter(self, x, windowRadius=1):
    succeeded, _ = self._call(
        "MeanOrVarianceFilter", x, [int(windowRadius), 1],
        [ctypes.c_int, ctypes.c_int]
    )
    return succeeded


def PriorBilateralFilter(self, f, spatialFWHM, intensityFWHM, prior=None):
    if prior is None or isinstance(prior, (int, float)):
        scale = 1.0 if prior is None else float(prior)
        return BilateralFilter(self, f, spatialFWHM, intensityFWHM, scale)
    if torch is not None and isinstance(f, torch.Tensor) and isinstance(prior, torch.Tensor):
        if f.is_cuda != prior.is_cuda or (f.is_cuda and f.device != prior.device):
            raise ValueError("f and prior must be on the same device")
    elif torch is not None and isinstance(f, torch.Tensor) and f.is_cuda:
        raise ValueError("CUDA input requires prior to be a CUDA tensor")
    if tuple(prior.shape) != tuple(f.shape):
        raise ValueError("prior must have the same shape as f")
    succeeded, _ = self._call(
        "PriorBilateralFilter", f,
        [float(spatialFWHM), float(intensityFWHM)],
        [ctypes.c_float, ctypes.c_float], [prior],
        extra_arrays_after_values=True
    )
    return succeeded


def BilateralFilter(self, f, spatialFWHM, intensityFWHM, scale=1.0):
    succeeded, _ = self._call(
        "BilateralFilter", f,
        [float(spatialFWHM), float(intensityFWHM), float(scale)],
        [ctypes.c_float, ctypes.c_float, ctypes.c_float]
    )
    return succeeded


def GuidedFilter(self, f, r, epsilon, numIter=1):
    succeeded, _ = self._call(
        "GuidedFilter", f, [int(min(r, 10)), float(epsilon), int(numIter)],
        [ctypes.c_int, ctypes.c_float, ctypes.c_int]
    )
    return succeeded


def dictionaryDenoising(self, f, dictionary, epsilon, sparsityThreshold):
    if not isinstance(dictionary, np.ndarray) or dictionary.dtype != np.float32:
        raise TypeError("dictionary must be a numpy.float32 array")
    if dictionary.ndim != 4 or not dictionary.flags.c_contiguous:
        raise ValueError("dictionary must be a C-contiguous 4D array")
    dims = tuple(int(size) for size in dictionary.shape)
    succeeded, _ = self._call(
        "dictionaryDenoising", f,
        [dims[0], dims[1], dims[2], dims[3], float(epsilon), int(sparsityThreshold)],
        [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
         ctypes.c_float, ctypes.c_int],
        [dictionary]
    )
    return succeeded


def TV_denoise(self, f, delta, beta, numIter, p=1.2, meanOverFirstDim=False):
    succeeded, _ = self._call(
        "TV_denoise", f,
        [float(delta), float(beta), float(p), int(numIter), bool(meanOverFirstDim)],
        [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_bool]
    )
    if not succeeded:
        raise RuntimeError("TV_denoise failed")
    return f



