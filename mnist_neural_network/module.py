import numpy as np
from abc import abstractmethod, ABC

class Network(object):
    def __init__(self, sizes):
        self.n_layers = len(sizes)
        self.sizes = sizes
        self.ws = [np.random.randn(sizes[l], sizes[l+1]) for l in range(self.n_layers-1)]
        self.bs = [np.random.randn(sizes[l]) for l in range(1, self.n_layers)]

    def __call__(self, x:np.ndarray):
        self.inp = x
        for l in range(self.n_layers-1):
            self.inp = self.inp @ self.ws[l] + self.bs[l]
        return self.inp 