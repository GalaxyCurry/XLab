import ctypes
import numpy as np
from numpy.ctypeslib import ndpointer

try:
    import torch
    has_torch = True
except:
    has_torch = False
    
def BlurFilter(self, f, FWHM=2.0):
    """Applies a blurring filter to the provided numpy array or torch tensor
    
    The provided input does not have to be projection or volume data. It can be any 3D numpy array of any size
    The filter is given by cos^2(pi/(2*FWHM) * i), i = -ceil(FWHM), ..., ceil(FWHM)
    This filter is very simular to a Gaussian filter, but is a FIR
    
    Args:
        f (C contiguous float32 numpy array or torch tensor): numpy array to smooth
        FWHM (float): the full width at half maximum (in number of pixels) of the filter
    
    Returns:
        f, the same as the input
    """
    
    if len(f.shape) == 3:
        N_1 = f.shape[0]
        N_2 = f.shape[1]
        N_3 = f.shape[2]
    elif len(f.shape) == 2:
        N_1 = 1
        N_2 = f.shape[0]
        N_3 = f.shape[1]
    
    #bool BlurFilter(float* f, int, int, int, float FWHM);
    self.libdenoise.BlurFilter.restype = ctypes.c_bool
    self.set_model()
    if has_torch == True and type(f) is torch.Tensor:
        self.libdenoise.BlurFilter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_bool]
        return self.libdenoise.BlurFilter(f.data_ptr(), N_1, N_2, N_3, FWHM, f.is_cuda == False)
    else:
        self.libdenoise.BlurFilter.argtypes = [ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_bool]
        return self.libdenoise.BlurFilter(f, N_1, N_2, N_3, FWHM, True)

      

        
def MeanFilter(self, x, windowRadius=1):
    r"""Applies a 3D mean filter to the provided numpy array
    
    The provided input does not have to be projection or volume data. It can be any 3D numpy array of any size
    This algorithm performs a 3D (2*r+1)^3 mean around each data value
    
    Args:
        x (C contiguous float32 numpy array or torch tensor): array to filter
        windowRadius (int): the radius of the window
    
    Returns:
        x, the same as the input
    """
    
    if len(x.shape) == 3:
        N_1 = x.shape[0]
        N_2 = x.shape[1]
        N_3 = x.shape[2]
    elif len(x.shape) == 2:
        N_1 = 1
        N_2 = x.shape[0]
        N_3 = x.shape[1]
    
    self.libdenoise.MeanOrVarianceFilter.restype = ctypes.c_bool
    self.set_model()
    if has_torch == True and type(x) is torch.Tensor:
        self.libdenoise.MeanOrVarianceFilter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_bool]
        return self.libdenoise.MeanOrVarianceFilter(x.data_ptr(), N_1, N_2, N_3, windowRadius, 1, x.is_cuda == False)
    else:
        self.libdenoise.MeanOrVarianceFilter.argtypes = [ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_bool]
        return self.libdenoise.MeanOrVarianceFilter(x, N_1, N_2, N_3, windowRadius, 1, True)

        






def PriorBilateralFilter(self, f, spatialFWHM, intensityFWHM, prior=None):
    """Performs 3D Bilateral Filter (BLF) denoising method where the intensity distance is measured against a prior image
    
    The provided input does not have to be projection or volume data. It can be any 3D numpy array of any size
    
    Args:
        f (C contiguous float32 numpy array or torch tensor): 3D array to denoise
        spatialFWHM (float): the FWHM (in number of pixels) of the spatial closeness term of the BLF
        intensityFWHM (float): the FWHM of the intensity closeness terms of the BLF
        prior (C contiguous float32 numpy array or torch tensor): 3D data prior used for the intensity distance
    
    Returns:
        f, the same as the input
    
    """
    if prior is None or isinstance(prior, (int, float)):
        return self.BilateralFilter(f, spatialFWHM, intensityFWHM, prior)
        
    if len(f.shape) == 3:
        N_1 = f.shape[0]
        N_2 = f.shape[1]
        N_3 = f.shape[2]
    elif len(f.shape) == 2:
        N_1 = 1
        N_2 = f.shape[0]
        N_3 = f.shape[1]
    
    self.libdenoise.PriorBilateralFilter.restype = ctypes.c_bool
    self.set_model()
    if has_torch == True and type(f) is torch.Tensor:
        self.libdenoise.PriorBilateralFilter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_bool]
        return self.libdenoise.PriorBilateralFilter(f.data_ptr(), N_1, N_2, N_3, spatialFWHM, intensityFWHM, prior.data_ptr(), f.is_cuda == False)
    else:
        self.libdenoise.PriorBilateralFilter.argtypes = [ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_bool]
        return self.libdenoise.PriorBilateralFilter(f, N_1, N_2, N_3, spatialFWHM, intensityFWHM, prior, True)

def BilateralFilter(self, f, spatialFWHM, intensityFWHM, scale=1.0):
    """Performs 3D (Scaled) Bilateral Filter (BLF) denoising method
    
    The provided input does not have to be projection or volume data. It can be any 3D numpy array of any size
    
    Args:
        f (C contiguous float32 numpy array or torch tensor): 3D array to denoise
        spatialFWHM (float): the FWHM (in number of pixels) of the spatial closeness term of the BLF
        intensityFWHM (float): the FWHM of the intensity closeness terms of the BLF
        scale (float): an optional argument to used a blurred volume (and this parameter specifies the FWHM of the blurring) to calculate the intensity closeness term
    
    Returns:
        f, the same as the input
    """
    
    if len(f.shape) == 3:
        N_1 = f.shape[0]
        N_2 = f.shape[1]
        N_3 = f.shape[2]
    elif len(f.shape) == 2:
        N_1 = 1
        N_2 = f.shape[0]
        N_3 = f.shape[1]
    
    self.libdenoise.BilateralFilter.restype = ctypes.c_bool
    self.set_model()
    if has_torch == True and type(f) is torch.Tensor:
        self.libdenoise.BilateralFilter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_bool]
        return self.libdenoise.BilateralFilter(f.data_ptr(), N_1, N_2, N_3, spatialFWHM, intensityFWHM, scale, f.is_cuda == False)
    else:
        self.libdenoise.BilateralFilter.argtypes = [ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_bool]
        return self.libdenoise.BilateralFilter(f, N_1, N_2, N_3, spatialFWHM, intensityFWHM, scale, True)

def GuidedFilter(self, f, r, epsilon, numIter=1):
    """Performs 3D Guided Filter denoising method
    
    The provided input does not have to be projection or volume data. It can be any 3D numpy array of any size
    
    Args:
        f (C contiguous float32 numpy array or torch tensor): 3D array to denoise
        r (int): the window radius (in number of pixels)
        epsilon (float): the degree of smoothing
        numIter (int): the number of iterations
    
    Returns:
        f, the same as the input
    """
    
    if len(f.shape) == 3:
        N_1 = f.shape[0]
        N_2 = f.shape[1]
        N_3 = f.shape[2]
    elif len(f.shape) == 2:
        N_1 = 1
        N_2 = f.shape[0]
        N_3 = f.shape[1]
    
    r = min(r,10)
    self.libdenoise.GuidedFilter.restype = ctypes.c_bool
    self.set_model()
    if has_torch == True and type(f) is torch.Tensor:
        self.libdenoise.GuidedFilter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_bool]
        return self.libdenoise.GuidedFilter(f.data_ptr(), N_1, N_2, N_3, r, epsilon, numIter, f.is_cuda == False)
    else:
        self.libdenoise.GuidedFilter.argtypes = [ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_bool]
        return self.libdenoise.GuidedFilter(f, N_1, N_2, N_3, r, epsilon, numIter, True)

def DictionaryDenoising(self, f, dictionary, sparsityThreshold=8, epsilon=0.0):
    """Represents 3D data by a sparse representation of an overcomplete dictionary, effectively denoising the data
    
    The provided input does not have to be projection or volume data. It can be any 3D numpy array of any size
    
    Args:
        f (C contiguous float32 numpy array or torch tensor): 3D array to denoise
        dictionary (C contiguous float32 numpy array): 4D array of dictionary patches
        sparsityThreshold (int): the maximum number of dictionary elements to use to represent a patch in the volume
        epsilon (float): the L^2 residual threshold to decide of the sparse dictionary representation is close enough (larger numbers perform stronger denoising)
    
    Returns:
        f, the same as the input
    """
    
    if len(f.shape) == 3:
        N_1 = f.shape[0]
        N_2 = f.shape[1]
        N_3 = f.shape[2]
    elif len(f.shape) == 2:
        N_1 = 1
        N_2 = f.shape[0]
        N_3 = f.shape[1]
    
    #bool dictionaryDenoising(float* f, int N_1, int N_2, int N_3, float* dictionary, int numElements, int N_d1, int N_d2, int N_d3, float epsilon, int sparsityThreshold, bool data_on_cpu);
    self.libdenoise.dictionaryDenoising.restype = ctypes.c_bool
    self.set_model()
    if has_torch == True and type(f) is torch.Tensor:
        self.libdenoise.dictionaryDenoising.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_bool]
        return self.libdenoise.dictionaryDenoising(f.data_ptr(), N_1, N_2, N_3, dictionary, dictionary.shape[0], dictionary.shape[1], dictionary.shape[2], dictionary.shape[3], epsilon, sparsityThreshold, f.is_cuda == False)
    else:
        self.libdenoise.dictionaryDenoising.argtypes = [ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_bool]
        return self.libdenoise.dictionaryDenoising(f, N_1, N_2, N_3, dictionary, dictionary.shape[0], dictionary.shape[1], dictionary.shape[2], dictionary.shape[3], epsilon, sparsityThreshold, True)




    

    
def TV_denoise(self, f, delta, beta, numIter, p=1.2, meanOverFirstDim=False):
    r"""Performs anisotropic Total Variation (TV) denoising to the provided 3D numpy array
    
    The provided inputs does not have to be projection or volume data. It can be any 3D numpy array of any size.
    This function performs a specifies number of iterations of minimizing the sum of an L2 loss and aTV functional using gradient descent.
    The step size calculation uses the method of Separable Quadratic Surrogate (see also TVquadForm).
    
    Args:
        f (C contiguous float32 numpy array): 3D numpy array
        delta (float): parameter for the Huber-like loss function used in TV
        beta (float): regularization strength
        numIter (int): number of iterations
        p (float): the exponent for the Huber-like loss function used in TV
    
    Returns:
        f, the same array as the input denoised
    """
    
    if len(f.shape) == 3:
        N_1 = f.shape[0]
        N_2 = f.shape[1]
        N_3 = f.shape[2]
    elif len(f.shape) == 2:
        N_1 = 1
        N_2 = f.shape[0]
        N_3 = f.shape[1]
    
    self.libdenoise.TV_denoise.restype = ctypes.c_bool
    self.set_model()
    if has_torch == True and type(f) is torch.Tensor:
        self.libdenoise.TV_denoise.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_bool, ctypes.c_bool]
        self.libdenoise.TV_denoise(f.data_ptr(), N_1, N_2, N_3, delta, beta, p, numIter, meanOverFirstDim, f.is_cuda == False)
    else:
        self.libdenoise.TV_denoise.argtypes = [ndpointer(ctypes.c_float, flags="C_CONTIGUOUS"), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_bool, ctypes.c_bool]
        self.libdenoise.TV_denoise(f, N_1, N_2, N_3, delta, beta, p, numIter, meanOverFirstDim, True)
    return f









def GramSchmidt(basisFcns):
    numDims = len(basisFcns.shape)-1
    if numDims < 1 or numDims > 3:
        return None
    
    for n in range(basisFcns.shape[0]):
        if numDims == 1:
            u = basisFcns[n,:]
        elif numDims == 2:
            u = basisFcns[n,:,:]
        elif numDims == 3:
            u = basisFcns[n,:,:]
        u = u / np.sqrt(np.sum(u**2))
        for m in range(0,n):
            if numDims == 1:
                v = basisFcns[m,:]
            elif numDims == 2:
                v = basisFcns[m,:,:]
            elif numDims == 3:
                v = basisFcns[m,:,:]
            u = u - np.sum(u*v)*v
        u = u / np.sqrt(np.sum(u**2))
        
        if numDims == 1:
            basisFcns[n,:] = u
        elif numDims == 2:
            basisFcns[n,:,:] = u
        elif numDims == 3:
            basisFcns[n,:,:] = u
    
    return basisFcns

def LegendrePolynomialBasis(order, x=None):
    from scipy.special import legendre

    if x is None:
        x = (np.array(range(order))-float(order-1)/2.0)*2.0/float(order)
        
    poly = np.zeros((order,x.size))
    for N in range(order):
        coeff = np.flip(np.array(legendre(N)))
        p = x.copy()
        p[:] = 0.0
        
        for n in range(len(coeff)):
            p = p + coeff[n]*x**n
        p = p / np.sqrt(np.sum(p**2))
        poly[N,:] = p[:]
    return poly


def DCTBasis(N,type=2):

    ns = np.array(range(N))

    basisFcns = np.zeros((N,N))
    for k in range(0,N):
        if type == 2:
            basisFcns[k,:] = np.cos(np.pi/float(N)*(ns+0.5)*float(k)) # DCT-II
        else:
            basisFcns[k,:] = np.cos(np.pi/float(N)*ns*float(k)) # DCT-I
            
    return basisFcns

def generateSeparableBasis(basisFcns,do3D=False):
    
    N_max = basisFcns.shape[0]
    if do3D == False:
        numTerms = N_max*N_max
        basisFunctions = np.zeros((numTerms, 1, N_max, N_max), dtype=np.float32)
        count = 0
        x = np.zeros((N_max,1))
        y = np.zeros((N_max,1))
        for i in range(N_max):
            x[:,0] = basisFcns[i,:]
            for j in range(N_max):
                y[:,0] = basisFcns[j,:]
                atom = np.matmul(x,y.T)
                
                if count > 0:
                    atom = atom - np.mean(atom)
                atom = atom / np.sqrt(np.sum(atom**2))
                
                basisFunctions[count,0,:,:] = atom
                count += 1
    else:
        numTerms = N_max*N_max*N_max
        basisFunctions = np.zeros((numTerms, N_max, N_max, N_max), dtype=np.float32)
        atom = np.zeros((N_max, N_max, N_max), dtype=np.float32)
        count = 0
        x = np.zeros((N_max,1))
        y = np.zeros((N_max,1))
        z = np.zeros((N_max,1))
        for i in range(N_max):
            x[:,0] = basisFcns[i,:]
            for j in range(N_max):
                y[:,0] = basisFcns[j,:]
                for k in range(N_max):
                    z[:,0] = basisFcns[k,:]

                    x_3d,y_3d,z_3d = np.meshgrid(x,y,z,indexing='ij')
                    atom = x_3d*y_3d*z_3d
                
                    if count > 0:
                        atom = atom - np.mean(atom)
                    atom = atom / np.sqrt(np.sum(atom**2))
                    
                    basisFunctions[count,:,:,:] = atom
                    count += 1
        
    return basisFunctions


def generateLegendreDictionary(N_max=8,do3D=False):
    
    basisFcns = LegendrePolynomialBasis(N_max)
    basisFcns = GramSchmidt(basisFcns)
    return generateSeparableBasis(basisFcns, do3D)


def generateDCTDictionary(N_max=8,do3D=False):

    basisFcns = DCTBasis(N_max)
    basisFcns = GramSchmidt(basisFcns)
    return generateSeparableBasis(basisFcns, do3D)


