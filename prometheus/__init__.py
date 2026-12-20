__all__ = ["models","getpsf","synth","groupfit","leastsquares","allfit","multifit",
           "ccddata","detection","aperture","morphology","sky","prometheus","utils","galfit","forced","load_example","coadd","rgb","rgb_image"]
__version__ = '1.5.1'

from .ccddata import CCDData
from .examples import load_example
from .coadd import coadd
from .rgb import rgb_image
from prometheus import prometheus as pm

read = CCDData.read
run = pm.run
