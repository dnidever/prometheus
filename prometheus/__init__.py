__all__ = ["models","getpsf","synth","groupfit","leastsquares","allfit","multifit",
           "ccddata","detection","aperture","morphology","sky","prometheus","utils","galfit","forced","load_example"]
__version__ = '1.4.1'

from .ccddata import CCDData
from .examples import load_example
from prometheus import prometheus as pm

read = CCDData.read
run = pm.run
