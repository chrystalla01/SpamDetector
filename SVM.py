from Classifier import Classifier

class SVM(Classifier):

    def predict(self, email):
        return super().classify()

    
model = SVM()
model.predict()
