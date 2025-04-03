import sys
import datetime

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
    formatted_date = now.strftime("%H:%M:%S")
    return formatted_date    
    
def decode(message: str):
    """Function to decode an input from another process into a specific requested functionality

    Args:
        message (str): Input line that was received from java
    """
    import Classifier as classifier
    
    if message.startswith("/classify"):
        import util.Timer as timer
        content = message[len("/classify "):]
        timer.start_timer()
        result = classifier.classify(content)
        timer.end_timer()
        print("/result " + str(result));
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


