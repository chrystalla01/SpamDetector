from spam_detector.des import DESFactory
from spam_detector.util import Log

des = DESFactory().KNORA_E(voting='weighted', k=10)

Log().info(des.predict(X=["Hello"]))