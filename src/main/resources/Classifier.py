
# Use log for printing messages to the console. When using this as part of the server the adapter will forward logging messages to the server logger
from ClassifierAdapter import info # General info to note what is happening with the process
from ClassifierAdapter import debug # Helpful debug info like current value states at different stages of execution; something thats 
from ClassifierAdapter import warn # Informs that something happened that might result in the application not doing what its supposed to down the line or someting is being used in an unintended way
from ClassifierAdapter import error # Informs of errors
from ClassifierAdapter import output # Use instead of print() for simple messages that don't belong to any level and wont be forward to java

def classify(email: str) -> bool:
    """ Interface method that uses a spam classifier system to tell whether a passed in email is spam or not. Should block caller until this return the result

    Args:
        email (str): A whole email with its metadata as a string

    Returns:
        bool: true if email is spam and false if not spam
    """
    
if __name__ == '__main__':
    info("Running classifier as standalone application")