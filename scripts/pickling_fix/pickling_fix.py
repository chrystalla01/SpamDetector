
from spam_detector.classifier.implementations import SVM, RuleBased, ExtraTrees, BERT, LSTM
from spam_detector.util.debug import Log


classifier = BERT().load()

Log().info("Loaded")

classifier.save()