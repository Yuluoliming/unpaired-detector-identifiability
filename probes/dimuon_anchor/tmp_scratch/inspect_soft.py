import inspect
import sys
sys.path.insert(0,'code')
from ml.neural_response import soft_core_sigma
print(inspect.signature(soft_core_sigma))
print(inspect.getsource(soft_core_sigma))
