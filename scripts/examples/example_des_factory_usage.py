from spam_detector.des import DESFactory
from spam_detector.util import Log

des = DESFactory().KNORA_BI(voting='weighted', k=5)

Log().info(des.predict(X=["Hello!"]))