
from spam_detector.classifier.implementations import SVM, RuleBased, ExtraTrees, BERT, LSTM


classifier = RuleBased().load()



classifier.save()