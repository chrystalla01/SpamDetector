import sys
import datetime
import Classifier as classifier

running_as_module = True;

def info(message: str):
    if(not running_as_module):
        print("/info " + message)    
    else:
        print(captureTimestamp() + " | (INFO) " + message)
    sys.stdout.flush()
    
def debug(message: str):
    if(not running_as_module):
        print("/debug " + message)    
    else:
        print(captureTimestamp() + " | (DEBUG) " + message)
    sys.stdout.flush()
        
def error(message: str):
    if(not running_as_module):
        print("/error " + message)    
    else:
        print(captureTimestamp() + " | (ERROR) " + message)
    sys.stdout.flush()
        
def warn(message: str):
    if(not running_as_module):
        print("/warn " + message)    
    else:
        print(captureTimestamp() + " | (WARN) " + message)
    sys.stdout.flush()
    
def output(message: str):
    if(running_as_module):
        print(captureTimestamp() + " | " + message)        
        sys.stdout.flush()
    
def captureTimestamp() -> str:
    now = datetime.datetime.now()
    formatted_date = now.strftime("%Y-%m %H:%M:%S")
    return formatted_date
    
def decode(message: str):
    """Function to classify 

    Args:
        message (str): Input line that was received from java
    """
    if message.startswith("/classify"):
        content = message[len("/classify "):]
        result = classifier.classify(content)
        print("/result " + result);
        sys.stdout.flush()
        return
    if message.startswith("/ping"):
        print("/pong")
        sys.stdout.flush()
        return

def stdinListener():
    while True:
        line = sys.stdin.readline()
        line.strip()
        debug("Received line at python adapter : " + line[:-1])
        if(line.startswith("/")):
            decode(line);
        else:
            error("Unrecognized command received at python adapter : " + line[:-1])
        

if __name__ == '__main__':
    running_as_module = False;
    stdinListener()


