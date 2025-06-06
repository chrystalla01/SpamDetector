
from spam_detector.classifier.implementations import SVM, RuleBased, ExtraTrees, BERT, LSTM
from spam_detector.util.debug import Log

#sys.modules['src'] = sys.modules['spam_detector']
#sys.modules['src.classifier'] = sys.modules['spam_detector.classifier']
#sys.modules['src.classifier.implementations'] = sys.modules['spam_detector.classifier.implementations']
#sys.modules['src.classifier.implementations.ExtraTrees'] = sys.modules[self.__class__.__module__] # remove
#sys.modules['src.classifier.base'] = sys.modules['spam_detector.classifier.base']
#sys.modules['src.vectorizer'] = sys.modules['spam_detector.vectorizers']
#CountVectorizer.__module__ = 'spam_detector.vectorizers.vectorizers'

classifier = BERT().load()

Log().info("Loaded")

        #del sys.modules['src']
        #del sys.modules['src.classifier']
        #del sys.modules['src.classifier.implementations']
        #del sys.modules['src.classifier.implementations.ExtraTrees']
        #del sys.modules['src.vectorizer']
        #self.__class__.__module__ = 'spam_detector.classifier.implementations.ExtraTrees'
        #self.__module__ = 'spam_detector.classifier.implementations.ExtraTrees'
        #AbstractClassifier.__module__ = 'spam_detector.classifier.base'
        #NewAbstractClassifier = type('AbstractClassifier', AbstractClassifier.__bases__, dict(AbstractClassifier.__dict__))
        #NewAbstractClassifier.__module__ = 'spam_detector.classifier.base'
        #CountVectorizer.__module__ = 'spam_detector.vectorizers.vectorizers'
#
        #
        #try:
        #    from spam_detector.vectorizers.vectorizers import CountVectorizer as ProjectCountVectorizer
        #    ProjectCountVectorizer.__module__ = 'spam_detector.vectorizers.vectorizers'
#
        #    # Optionally patch any existing CountVectorizer instances:
        #    for attr_name, attr_value in classifier_instance.__dict__.items():
        #        if isinstance(attr_value, ProjectCountVectorizer):
        #            attr_value.__class__.__module__ = 'spam_detector.vectorizers.vectorizers'
        #except ImportError:
        #    Log().warning("Could not patch CountVectorizer — import failed.")
        #    

classifier.save()