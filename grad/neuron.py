import sympy as sp
import random
import uuid

x = sp.Symbol("x")
sigmoid = 1/(1 - sp.exp(-x))

class Neuron:
    def __init__(self, inp, functional, id=uuid.uuid4(), deriv=None, _childs=None, _parents=None):
        self._input = sp.Symbol(f"x_{id}")       
        self._childs = _childs
        self._parents= _parents

        self.w = random.uniform(0, 1)
        self.b = random.uniform(0, 1) 

        self.f = functional.subs({"x": sp.Symbol("w") * self._input + sp.Symbol("b")})
        self.deriv = sp.diff(self.f, self._input) if not deriv else deriv

    def __call__(self, x):
        output = self.f.subs({
            self._input.__repr__(): x,
            "w": self.w,
            "b": self.b
        }).evalf()
        
        outputs = []
        for c in self._childs:
            outputs.extend(c(output))
        return outputs
    
    def __gen_child(self, other):
        self._childs = [] if self._childs == None else self._childs
        self._childs.append(other)

    def __mul__(self, other):
        func = self.functional * other.functional
        self.__gen_child(Neuron(func, _parents=[self]))
    
    def __add__(self, other):
        func = self.functional + other.functional
        self.__gen_child(Neuron(func, _parents=[self]))   
    
    def __backward(self):
        assert self.deriv != None, "Derivative not defined"

