import numpy as np


def GramSchmidt(basisFcns):
    numDims = len(basisFcns.shape) - 1
    if numDims < 1 or numDims > 3:
        return None

    for n in range(basisFcns.shape[0]):
        u = basisFcns[n]
        norm = np.sqrt(np.sum(u ** 2))
        if norm == 0:
            continue
        u = u / norm
        for m in range(n):
            v = basisFcns[m]
            u = u - np.sum(u * v) * v
        norm = np.sqrt(np.sum(u ** 2))
        if norm != 0:
            basisFcns[n] = u / norm
    return basisFcns


def LegendrePolynomialBasis(order, x=None):
    from scipy.special import legendre

    if x is None:
        x = (np.array(range(order)) - float(order - 1) / 2.0) * 2.0 / float(order)

    poly = np.zeros((order, x.size))
    for n in range(order):
        coeff = np.flip(np.array(legendre(n)))
        p = np.zeros_like(x)
        for degree in range(len(coeff)):
            p = p + coeff[degree] * x ** degree
        norm = np.sqrt(np.sum(p ** 2))
        if norm != 0:
            p = p / norm
        poly[n, :] = p[:]
    return poly


def DCTBasis(N, type=2):
    ns = np.array(range(N))
    basisFcns = np.zeros((N, N))
    for k in range(N):
        if type == 2:
            basisFcns[k, :] = np.cos(np.pi / float(N) * (ns + 0.5) * float(k))
        else:
            basisFcns[k, :] = np.cos(np.pi / float(N) * ns * float(k))
    return basisFcns


def generateSeparableBasis(basisFcns, do3D=False):
    N_max = basisFcns.shape[0]
    if not do3D:
        basisFunctions = np.zeros((N_max * N_max, 1, N_max, N_max), dtype=np.float32)
        count = 0
        for i in range(N_max):
            for j in range(N_max):
                atom = np.outer(basisFcns[i, :], basisFcns[j, :])
                if count > 0:
                    atom = atom - np.mean(atom)
                norm = np.sqrt(np.sum(atom ** 2))
                if norm != 0:
                    atom = atom / norm
                basisFunctions[count, 0, :, :] = atom
                count += 1
    else:
        basisFunctions = np.zeros(
            (N_max ** 3, N_max, N_max, N_max), dtype=np.float32
        )
        count = 0
        for i in range(N_max):
            for j in range(N_max):
                for k in range(N_max):
                    atom = (
                        basisFcns[i, :, None, None]
                        * basisFcns[j, None, :, None]
                        * basisFcns[k, None, None, :]
                    )
                    if count > 0:
                        atom = atom - np.mean(atom)
                    norm = np.sqrt(np.sum(atom ** 2))
                    if norm != 0:
                        atom = atom / norm
                    basisFunctions[count, :, :, :] = atom
                    count += 1
    return basisFunctions


def generateLegendreDictionary(N_max=8, do3D=False):
    basisFcns = GramSchmidt(LegendrePolynomialBasis(N_max))
    return generateSeparableBasis(basisFcns, do3D)


def generateDCTDictionary(N_max=8, do3D=False):
    basisFcns = GramSchmidt(DCTBasis(N_max))
    return generateSeparableBasis(basisFcns, do3D)