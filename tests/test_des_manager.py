from spam_detector.des import DESFactory
from spam_detector.util import Log

#des0 = DESFactory().KNORA_U(voting='weighted', anomaly_detection=True)
des1 = DESFactory().KNORA_E(voting='weighted', k=10)
des2 = DESFactory().KNORA_BI(voting='weighted')
des3 = DESFactory().META_DES(voting="weighted", k=3)

#Log().info(des0.predict(X=["Hello"]))
Log().info(des1.predict(X=["Hello"]))
Log().info(des2.predict(X=["Hello"]))
Log().info(des3.predict(X=["Hello"]))


